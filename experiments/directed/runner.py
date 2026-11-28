"""Run fixed train-only directed augmentation on published Aptamer-Disjoint folds."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from rdkit import RDLogger

from .io_utils import (ARMS, FEATURES, HERE, MODES, POLICIES, ROOT, SEEDS, WORK,
                      committed, configuration, csv_save, file_sha256, frame_hash,
                      identity, lock, read, save)
from .core import common_budget, eligible_parents, isolation_scores, select_parents
from src.benchmark_augmentation import augment, stable_seed
from src.benchmark_data import digest, pair_key
from src.benchmark_models import fit_predict

from experiments.common import sequence_matrix


class TrainGuard:
    def __init__(self, train):
        self.original_pairs = {pair_key(row) for row in train.to_dict("records")}

    def rejection(self, candidate):
        return "original_train_pair" if pair_key(candidate) in self.original_pairs else None


def train_scores(train_features, sequences, similarity):
    if list(train_features.columns) != FEATURES:
        raise ValueError("Scoring accepts training features only.")
    unique_train = sorted(set(train_features.sequence))
    positions = {sequence: i for i, sequence in enumerate(sequences)}
    indices = [positions[sequence] for sequence in unique_train]
    # Only this train x train submatrix reaches the scoring function.
    return isolation_scores(unique_train, similarity[np.ix_(indices, indices)])


def check_pool(pool, train, mode):
    if pool.empty:
        return
    if not pool.parent_row_id.is_unique or pool.candidate_id.duplicated().any():
        raise ValueError("Expected one candidate per parent.")
    parents = train.set_index("row_id").loc[pool.parent_row_id]
    assert np.array_equal(parents.label.to_numpy(), pool.label.to_numpy())
    assert np.array_equal(parents.type.to_numpy(), pool.type.to_numpy())
    assert pool.is_synthetic.all()
    assert np.array_equal(parents.sequence.to_numpy(), pool.parent_sequence.to_numpy())
    assert (parents.sequence.to_numpy() != pool.sequence.to_numpy()).all()
    mol_changed = parents.canonical_smiles.to_numpy() != pool.canonical_smiles.to_numpy()
    assert mol_changed.all() if mode == "DualAug" else not mol_changed.any()
    guard = TrainGuard(train)
    assert all(guard.rejection(row) is None for row in pool.to_dict("records"))
    assert all(pool.hamming == 4) and all(pool.bp_distance <= 2) and all(pool.delta_mfe <= 2)
    if mode == "DualAug":
        assert all(pool.tanimoto >= .60) and all(pool.delta_mw <= 50) and all(pool.delta_logp <= .80)


def build_pool(train, mode, generation_seed, folder, parent_limit=None):
    path = folder/f"{mode}_pool.csv"
    meta = folder/f"{mode}_pool.json"
    info = committed(folder, meta)
    if info is not None:
        if (info["train_sha256"] != frame_hash(train)
                or info["generation_seed"] != generation_seed or info["parent_limit"] != parent_limit):
            raise ValueError("Cached candidate parents differ.")
        pool = pd.read_csv(path, float_precision="round_trip")
    else:
        parents = eligible_parents(train)
        if parent_limit is not None:
            parents = pd.concat([
                group.sample(min(parent_limit, len(group)), random_state=1729)
                for _, group in parents.groupby("label")
            ]).sort_values("row_id").reset_index(drop=True)
        print(f"Generating {mode}, eligible parents {len(parents)}", flush=True)
        _, stats, pool = augment(parents, "seq" if mode=="SeqAug" else "dual", 1,
                                 seed=generation_seed, guard=TrainGuard(train),
                                 candidate_limit=16, max_attempts=128)
        if pool.empty:
            raise ValueError(f"{mode}: no accepted candidates")
        pool["parent_sequence"] = train.set_index("row_id").loc[pool.parent_row_id].sequence.to_numpy()
        pool["candidate_id"] = [digest([*pair_key(row), int(row["label"])])
                                for row in pool.to_dict("records")]
        pool = pool.sort_values("candidate_id").reset_index(drop=True)
        checksum = csv_save(path, pool)
        save(meta, {"train_sha256":frame_hash(train), "generation_seed":generation_seed,"parent_limit":parent_limit,
                    "stats":stats, "files":{path.name:checksum}})
    check_pool(pool, train, mode)
    return pool


def prepare_selection(train, scores, seed, fold, folder, parent_limit=None):
    """The complete generation and selection path receives only train-derived values."""
    folder.mkdir(parents=True, exist_ok=True)
    selection_path = folder/"selection.json"
    cached = committed(folder, selection_path)
    if cached is not None:
        if (cached["train_sha256"] != frame_hash(train) or cached["scores_sha256"] != frame_hash(scores)
                or cached["seed"] != seed or cached["fold"] != fold or cached["parent_limit"] != parent_limit):
            raise ValueError("Selection inputs changed.")
        return cached
    generation_seed = stable_seed("directed_v1", seed, fold, "candidates")
    pools = {mode: build_pool(train, mode, generation_seed, folder, parent_limit) for mode in MODES}
    budget = common_budget(pools)
    files = {}
    diagnostics = {}
    for mode, pool in pools.items():
        for suffix in ("_pool.csv", "_pool.json"):
            name = mode+suffix
            files[name] = file_sha256(folder/name)
        selection_seed = stable_seed("directed_v1", seed, fold, mode, "selection")
        for policy in POLICIES:
            arm = f"{policy}_{mode}"
            selected = select_parents(pool, scores, budget, policy, selection_seed)
            assert all(selected.label.eq(label).sum() == count for label, count in budget.items())
            assert set(selected.candidate_id) <= set(pool.candidate_id)
            files[arm+"_used.csv"] = csv_save(folder/(arm+"_used.csv"), selected)
            distances = scores.set_index("sequence").loc[selected.parent_sequence].isolation
            diagnostics[arm] = {
                "selected_rows":len(selected), "unique_parent_aptamers":selected.parent_sequence.nunique(),
                "mean_parent_isolation_per_added_row":float(distances.mean()),
                "median_parent_isolation_per_added_row":float(distances.median()),
            }
    result = {"train_sha256":frame_hash(train), "scores_sha256":frame_hash(scores),
              "seed":seed,"fold":fold,"generation_seed":generation_seed,"parent_limit":parent_limit,"budget":budget,
              "files":files,"selection_diagnostics":diagnostics,
              "test_access_during_generation_or_selection":False}
    save(selection_path, result)
    print(f"Committed selection fold={fold} seed={seed}, per-class budget {budget}", flush=True)
    return result


def fit_arm(train, target_features, config, model_seed, arm, folder, selection):
    path = folder/(arm+".json")
    info = committed(folder,path)
    if info is not None:
        if (info["target_features_sha256"] != frame_hash(target_features)
                or info["train_sha256"] != frame_hash(train) or info["config"] != config
                or info["model_seed"] != model_seed
                or info["selection_sha256"] != file_sha256(folder/"selection.json")):
            raise ValueError("Cached training or prediction inputs changed.")
        return
    augmented = train
    if arm != "Baseline":
        extra = pd.read_csv(folder/(arm+"_used.csv"), float_precision="round_trip")
        augmented = pd.concat([train, extra], ignore_index=True)
    start = time.monotonic()
    pred, training = fit_predict(augmented, target_features, "LightGBM", model_seed, config)
    pred = np.asarray(pred)
    assert len(pred)==len(target_features) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
    filename = arm+"_predictions.csv"
    checksum = csv_save(folder/filename, pd.DataFrame({"row_id":target_features.row_id, "prediction":pred}))
    save(path, {"arm":arm, "model_seed":model_seed,"config":config,
                "selection_sha256":file_sha256(folder/"selection.json"),
                "train_sha256":frame_hash(train), "target_features_sha256":frame_hash(target_features),
                "files":{filename:checksum}, "training":training, "seconds":time.monotonic()-start})
    print(f"Fit {arm} finished in {time.monotonic()-start:.1f}s", flush=True)


def run_block(raw, splits, config, fold, seed, root, sequences, similarity, smoke):
    folder = root/f"fold{fold}"/f"seed{seed}"
    done = committed(folder, folder/"complete.json")
    if done is not None:
        print(f"CACHE fold={fold} seed={seed}", flush=True)
        return
    train = raw.loc[sorted(splits[fold]["train_idx"])].reset_index(drop=True)
    scores = train_scores(train[FEATURES], sequences, similarity)
    folder.mkdir(parents=True, exist_ok=True)
    csv_save(folder/"train_isolation.csv",scores)
    selection = prepare_selection(train, scores, seed, fold, folder, parent_limit=16 if smoke else None)
    # All train-only choices are committed before loading the held-out fold for prediction/audit.
    test = raw.loc[sorted(splits[fold]["val_idx"])].reset_index(drop=True)
    for arm in ARMS:
        fit_arm(train,test[FEATURES],config,seed,arm,folder,selection)
    from .evaluate import evaluate_block
    evaluation = evaluate_block(train,test,selection,folder,sequences,similarity)
    save(folder/"evaluation.json",evaluation)
    names = ["selection.json","train_isolation.csv","evaluation.json",*selection["files"]]
    for arm in ARMS:
        names.extend([arm+".json",arm+"_predictions.csv"])
    save(folder/"complete.json",{"fold":fold,"seed":seed,"smoke":smoke,
         "files":{name:file_sha256(folder/name) for name in names}})
    print(f"DONE fold={fold} seed={seed}",flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan","smoke","run","report"),default="plan")
    parser.add_argument("--folds",type=int,nargs="+",choices=range(5),default=list(range(5)))
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    parser.add_argument("--output-dir",type=Path,default=ROOT)
    args = parser.parse_args(argv)
    if len(set(args.folds))!=len(args.folds) or len(set(args.seeds))!=len(args.seeds):
        raise ValueError("Duplicate folds/seeds")
    root = args.output_dir / ("smoke" if args.stage=="smoke" else "run")
    RDLogger.DisableLog("rdApp.warning")
    with lock(root):
        raw,splits,config = configuration()
        identity(root)
        sequences,similarity,_ = sequence_matrix(raw)
        if args.stage == "plan":
            plan = []
            for fold in args.folds:
                train=raw.loc[sorted(splits[fold]["train_idx"])].reset_index(drop=True)
                scores=train_scores(train[FEATURES],sequences,similarity)
                csv_save(root/f"fold{fold}"/"train_isolation_plan.csv",scores)
                plan.append({"fold":fold,"train_rows":len(train),"train_sequences":len(scores),
                             "eligible_training_pairs":len(eligible_parents(train)),
                             "isolation_min":float(scores.isolation.min()),
                             "isolation_max":float(scores.isolation.max())})
            save(root/"plan.json",{"folds":plan,"seeds":args.seeds,
                 "fits":len(args.folds)*len(args.seeds)*len(ARMS),"complete_training":False})
            print(json.dumps(plan,indent=2),flush=True)
            print("Planned fits:",len(args.folds)*len(args.seeds)*len(ARMS))
            return
        if args.stage in ("smoke","run"):
            for fold in args.folds:
                for seed in args.seeds:
                    run_block(raw,splits,config,fold,seed,root,sequences,similarity,args.stage=="smoke")
        from .evaluate import summarize
        summarize(root,smoke=args.stage=="smoke")


if __name__=="__main__":
    main()
