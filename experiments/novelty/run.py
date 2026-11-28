"""Matched, fixed augmentation strategies on published folds. Run from project root in WSL."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import DataStructs, RDLogger
from .common import (OUT, FEATURES, PROTOCOLS, SEED, ACTIONS, frames, inputs, prepared,
                    lock, save, read, file_sha256, auc)
from src.benchmark_augmentation import augment, stable_seed
from src.benchmark_data import pair_key, sequence_key, molecule_info
from src.benchmark_models import fit_predict

MODES = dict(SeqAug="seq", MolAug="mol", DualAug="dual")

class SyntheticGuard:
    """Allow original published rows. Screen every synthetic pair against held-out covariates."""
    def __init__(self, train, target_features, protocol):
        assert list(target_features.columns) == FEATURES
        self.protocol = protocol
        self.original_pairs = {pair_key(r) for r in train.to_dict("records")}
        self.test_pairs = {pair_key(r) for r in target_features.to_dict("records")}
        assert not self.original_pairs & self.test_pairs
        self.parents = train.set_index("row_id")
        self.test_seq = sorted(set(target_features.sequence))
        self.normalized = {sequence_key(s) for s in self.test_seq}
        self.mols = set(target_features.canonical_smiles)
        mol_info = [molecule_info(s) for s in sorted(self.mols)]
        self.test_fps = [x[0] for x in mol_info]
        self.scaffolds = {x[1] for x in mol_info if x[1]}
        self.cache = {}

    def rejection(self, row):
        key = pair_key(row)
        if key in self.original_pairs:
            return "original_training_pair"
        if key in self.test_pairs:
            return "heldout_pair"
        parent = self.parents.loc[int(row["parent_row_id"])]
        if self.protocol == "apt":
            candidate = row["sequence"]
            if sequence_key(candidate) in self.normalized:
                return "heldout_exact_sequence"
            if candidate == parent.sequence:
                return None
            if candidate not in self.cache:
                # The generated sequence is the second argument, as the training sequence is
                # in the novelty audit. Both quick ratios are rigorous upper bounds.
                sm = SequenceMatcher(None, "", candidate)
                close = False
                for query in self.test_seq:
                    sm.set_seq1(query)
                    if sm.real_quick_ratio() >= .8 and sm.quick_ratio() >= .8 and sm.ratio() >= .8:
                        close = True
                        break
                self.cache[candidate] = "heldout_close_sequence" if close else None
        else:
            candidate = row["canonical_smiles"]
            if candidate in self.mols:
                return "heldout_exact_molecule"
            if candidate == parent.canonical_smiles:
                return None
            if candidate not in self.cache:
                fp, scaffold = molecule_info(candidate)
                close = scaffold in self.scaffolds or max(DataStructs.BulkTanimotoSimilarity(fp, self.test_fps)) >= .8
                self.cache[candidate] = "heldout_close_molecule" if close else None
        return self.cache[candidate]

def parent_pool(train):
    # Contradictory training observations remain real observations; none can supply a synthetic label.
    keys = ["type", "sequence", "canonical_smiles"]
    concordant = train.groupby(keys)["label"].transform("nunique").eq(1)
    return train[concordant].drop_duplicates(keys).reset_index(drop=True)

def artifact(folder, name, frame):
    path = folder / name
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)
    return file_sha256(path)

def block(raw_train, target, protocol, fold, folder, smoke):
    train = raw_train
    if smoke:
        train = pd.concat([part.sample(n=min(32, len(part)), random_state=SEED)
                           for _, part in train.groupby("label")]).sort_values("row_id").reset_index(drop=True)
        target = target.sample(n=min(32, len(target)), random_state=SEED).sort_values("row_id").reset_index(drop=True)
    folder.mkdir(parents=True, exist_ok=True)
    guard = SyntheticGuard(train, target, protocol)
    eligible = parent_pool(train)
    seed = stable_seed(SEED, "published-novelty", protocol, fold)
    pools = {}
    for action, mode in MODES.items():
        path = folder / (action + "_pool.csv")
        meta = folder / (action + "_pool.json")
        if meta.exists():
            assert file_sha256(path) == read(meta)["sha256"]
            extra = pd.read_csv(path)
        else:
            print(f"{protocol}/{fold}: generating {action}, parents={len(eligible)}", flush=True)
            _, stats, extra = augment(eligible, mode, 1, seed=seed, guard=guard,
                                      candidate_limit=16, max_attempts=128)
            if extra.empty:
                extra = pd.DataFrame(columns=FEATURES + ["label","parent_row_id"])
            checksum = artifact(folder, path.name, extra)
            save(meta, {"sha256":checksum, "stats":stats})
        assert set(extra.parent_row_id) <= set(eligible.row_id)
        assert all(guard.rejection(r) is None for r in extra.to_dict("records"))
        if len(extra):
            parents = train.set_index("row_id").loc[extra.parent_row_id]
            assert np.array_equal(parents.label.to_numpy(), extra.label.to_numpy())
        pools[action] = extra
    budget = {label: min(int((pool.label == label).sum()) for pool in pools.values()) for label in (0,1)}
    if not sum(budget.values()):
        raise ValueError("No matched augmentation available in this block.")
    return train, target, seed, pools, budget

def execute(raw, splits, cfg, protocol, fold, root, smoke=False):
    folder = root / protocol / f"fold{fold}"
    train, test = frames(raw, splits[protocol][fold])
    target = test[FEATURES]
    if (folder / "complete.json").exists():
        done = read(folder/"complete.json")
        for name, checksum in done["files"].items():
            assert file_sha256(folder/name) == checksum, name
        print(f"CACHE {protocol}/{fold}", flush=True)
        return
    train, target, seed, pools, budget = block(train, target, protocol, fold, folder, smoke)
    result = pd.DataFrame({"row_id":target.row_id.tolist()})
    if smoke:
        result["Baseline"], _ = fit_predict(train, target, "LightGBM", SEED, cfg)
    else:
        frozen = pd.read_csv(OUT/"rows.csv", float_precision="round_trip")
        frozen = frozen[(frozen.protocol == protocol) & (frozen.fold == fold)]
        assert frozen.row_id.tolist() == result.row_id.tolist() and frozen.label.tolist() == test.label.tolist()
        result["Baseline"] = frozen.baseline.to_numpy()
    files = {}
    for action, pool in pools.items():
        pieces = [pool[pool.label == label].sample(n=count, random_state=stable_seed(seed, action, label))
                  for label, count in budget.items()]
        selected = pd.concat(pieces).sort_values("parent_row_id").reset_index(drop=True)
        augmented = pd.concat([train, selected], ignore_index=True)
        pred, _ = fit_predict(augmented, target, "LightGBM", SEED, cfg)
        assert np.isfinite(pred).all() and ((0 <= pred) & (pred <= 1)).all()
        result[action] = pred
        name = action + "_used.csv"
        files[name] = artifact(folder,name,selected)
        for suffix in ("_pool.json","_pool.csv"):
            files[action+suffix] = file_sha256(folder/(action+suffix))
    assert result.columns.tolist() == ["row_id", *ACTIONS]
    files["predictions.csv"] = artifact(folder,"predictions.csv",result)
    save(folder/"complete.json",{"protocol":protocol,"fold":fold,"smoke":smoke,
         "rows":len(result),"matched_additions_per_action":budget,"files":files})
    print(f"DONE {protocol}/{fold}: {len(result)} test rows, matched synthetic {budget}", flush=True)

def _main(argv=None):
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true", help="Tiny engineering test; separate directory")
    args = parser.parse_args(argv)
    from . import common, prepare, report
    OUT = args.output_dir.resolve()
    common.OUT = prepare.OUT = report.OUT = OUT
    # RDKit's known reaction-template warnings would otherwise dominate the terminal.
    RDLogger.DisableLog("rdApp.warning")
    from experiments.common import provenance
    if not (OUT/"prepared.json").exists():
        from .prepare import main as prepare
        prepare()
    if prepared()["runtime"] != provenance():
        raise ValueError("Prepared novelty inputs belong to another code/environment; use a new output directory")
    raw, splits, cfg = inputs()
    root = OUT / ("smoke" if args.smoke else "run")
    identity = {"prepared":file_sha256(OUT/"prepared.json"), "run_code":file_sha256(Path(__file__)),
                "common_code":file_sha256(Path(__file__).with_name("common.py")), "seed":SEED}
    if (root/"identity.json").exists():
        assert read(root/"identity.json") == identity, "Cached run belongs to a different protocol."
    else:
        save(root/"identity.json", identity)
    for protocol in args.protocols:
        for fold in args.folds:
            execute(raw, splits, cfg, protocol, fold, root, args.smoke)
    if not args.smoke:
        from .report import summarize
        summarize()

def main(argv=None):
    from experiments.common import lock as output_lock
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args, _ = parser.parse_known_args(argv)
    with output_lock(args.output_dir):
        _main(argv)

if __name__ == "__main__":
    main()
