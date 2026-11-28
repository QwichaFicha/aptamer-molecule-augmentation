"""python -m experiments.shift.runner --help. Defaults to preflight, never training."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd

from src.benchmark import (Condition, atomic_json, environment_manifest, evaluation_lock,
                           materialize_training)
from src.benchmark_augmentation import stable_seed
from src.benchmark_data import (PROTOCOLS, LeakageGuard, build_splits, digest, entity_groups,
                                file_sha256, load_dataset, stratified_subset)
from src.benchmark_models import fit_predict, metrics
from experiments.shift.core import (ACTIONS, TRAIN_COLUMNS, features_only, require_features,
                                    shift_report, fit_policy, decide)

ROOT = Path(__file__).resolve().parents[2]
VERSION = "nested-pilot-0.1"
MODES = dict(zip(ACTIONS, ("none", "seq", "mol", "dual")))

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def runtime_identity():
    # Output directories and unrelated dirty files must not change numerical
    # identity. Keep git status as execution provenance, not as a cache key.
    env = environment_manifest()
    git_status = env.pop("git_status", None)
    return env, git_status

def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing immutable artifact differs: {path}")
    else:
        atomic_json(path, value)

def frame_digest(frame):
    return digest(frame.to_dict("records"))

def write_csv(path, frame):
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.17g", lineterminator="\n")
    temp.replace(path)

def validate_train(train):
    if set(train.columns) != set(TRAIN_COLUMNS) or set(train.label.unique()) != {0, 1}:
        raise ValueError("Expected clean training frame with both classes and no metadata")
    require_features(features_only(train))

def inner_plan(train, forbidden_ids=()):
    validate_train(train)
    if set(train.row_id) & set(forbidden_ids):
        raise ValueError("Outer target entered inner planner")
    groups = entity_groups(features_only(train), .8, .8)
    splits, stats = build_splits(train, groups, n_splits=3, seed=31415)
    plan = []
    for protocol in PROTOCOLS:
        for fold, (tr, va) in enumerate(splits[protocol]):
            ids_tr, ids_va = train.iloc[tr].row_id.tolist(), train.iloc[va].row_id.tolist()
            if set(ids_tr) & set(ids_va) or set(ids_tr + ids_va) != set(train.row_id):
                raise ValueError("Invalid inner partition")
            plan.append({"episode_id": f"{protocol}/{fold}", "protocol": protocol,
                         "train_row_ids": ids_tr, "validation_row_ids": ids_va})
    return {"episodes": plan, "statistics": stats}

def condition(action):
    return Condition() if action == "none" else Condition(MODES[action], 1, matched_modalities=True)

def cached_trial(path, identity, target):
    record = read(path)
    if record["identity"] != identity or record["trial_id"] != digest(identity):
        raise ValueError("Cached trial identity mismatch")
    payload = {k: v for k, v in record.items() if k != "record_sha256"}
    if digest(payload) != record["record_sha256"]:
        raise ValueError("Cached trial metadata checksum mismatch")
    for filename, checksum in record["artifact_hashes"].items():
        if Path(filename).name != filename or file_sha256(path.parent / filename) != checksum:
            raise ValueError("Corrupt cached artifact")
    preds = pd.read_csv(path.with_suffix(".predictions.csv"), float_precision="round_trip")
    if preds.columns.tolist() != ["row_id", "prediction"] or preds.row_id.tolist() != target.row_id.tolist():
        raise ValueError("Cached predictions do not match target row IDs")
    values = preds.prediction.to_numpy()
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid cached predictions")
    return values, record

def trials(train, target, protocol, scope, models, seed, config, code_id, directory):
    """No target labels. One materialization per action shared by models."""
    validate_train(train)
    require_features(target)
    if set(train.row_id) & set(target.row_id):
        raise ValueError("Training/target row overlap")
    directory.mkdir(parents=True, exist_ok=True)
    guard = LeakageGuard(target, protocol, .8, .8)
    if any(guard.rejection(r) for r in train.to_dict("records")):
        raise ValueError("Real training data violate declared held-out guard")
    aug_seed = stable_seed(seed, *scope, "augmentation")
    model_seed = stable_seed(seed, *scope, "model")
    output = {model: {} for model in models}
    tr_hash, target_hash = frame_digest(train), frame_digest(target)
    for action in ACTIONS:
        c = condition(action)
        materialized = None
        for model in models:
            identity = {"version": VERSION, "code_id": code_id, "scope": list(scope),
                        "train_sha256": tr_hash, "target_features_sha256": target_hash,
                        "protocol": protocol, "model": model, "seed": seed, "config": config,
                        "condition": asdict(c), "action": action,
                        "augmentation_seed": aug_seed, "model_seed": model_seed}
            trial_id = digest(identity)
            path = directory / (trial_id + ".json")
            if path.exists():
                predictions, record = cached_trial(path, identity, target)
                print(f"CACHE {'/'.join(map(str, scope))} {model} {action}", flush=True)
            else:
                if materialized is None:
                    materialized = materialize_training(train, c, aug_seed, guard, config)
                augmented, stats, extra = materialized
                if len(extra) and (not set(extra.parent_row_id) <= set(train.row_id)
                                   or any(guard.rejection(r) for r in extra.to_dict("records"))):
                    raise ValueError("Invalid synthetic parent or held-out collision")
                predictions, training = fit_predict(augmented, target, model, model_seed, config)
                predictions = np.asarray(predictions, dtype=float)
                if len(predictions) != len(target) or not np.isfinite(predictions).all():
                    raise ValueError("Invalid predictions")
                pf, af = path.with_suffix(".predictions.csv"), path.with_suffix(".augmentation.csv")
                write_csv(pf, pd.DataFrame({"row_id": target.row_id.to_numpy(), "prediction": predictions}))
                cols = [k for k in ("parent_row_id", "type", "sequence", "canonical_smiles", "label",
                                   "hamming", "bp_distance", "delta_mfe", "structure_similarity",
                                   "tanimoto", "delta_mw", "delta_logp") if k in extra.columns]
                saved = extra[cols] if len(extra) else pd.DataFrame(columns=["parent_row_id", "type", "sequence", "canonical_smiles", "label"])
                write_csv(af, saved)
                record = {"trial_id": trial_id, "identity": identity, "training": training,
                          "augmentation": stats, "train_row_ids": train.row_id.tolist(),
                          "target_row_ids": target.row_id.tolist(),
                          "artifact_hashes": {p.name: file_sha256(p) for p in (pf, af)}}
                record["record_sha256"] = digest(record)
                atomic_json(path, record)
                print(f"FIT {'/'.join(map(str, scope))} {model} {action} added={len(extra)}", flush=True)
            output[model][action] = {"predictions": predictions, "trial_id": trial_id,
                                     "row_ids": target.row_id.tolist()}
    return output

def run_block(train, target, plan, protocol, fold, models, seed, config, code_id, output):
    """Entire selection path. Signature intentionally has no outer target labels."""
    require_features(target)
    validate_train(train)
    if set(train.row_id) & set(target.row_id):
        raise ValueError("Outer training/target overlap")
    output.mkdir(parents=True, exist_ok=True)
    immutable(output / "inner_splits.json", plan)
    episodes = {model: [] for model in models}
    indexed = train.set_index("row_id", drop=False)
    for e in plan["episodes"]:
        itr = indexed.loc[e["train_row_ids"]].reset_index(drop=True)
        val = indexed.loc[e["validation_row_ids"]].reset_index(drop=True)
        if set(itr.row_id) & set(target.row_id) or set(val.row_id) & set(target.row_id):
            raise ValueError("Outer rows entered inner episode")
        vf = features_only(val)
        shift = shift_report(features_only(itr), vf)
        pred = trials(itr, vf, e["protocol"], (protocol, fold, e["episode_id"]),
                      models, seed, config, code_id, output / "trials")
        for model in models:
            scores = {a: metrics(val.label.to_numpy(), pred[model][a]["predictions"]) for a in ACTIONS}
            episodes[model].append({"episode_id": e["episode_id"], "z": shift["z"],
                                    "shift_report": shift, "metrics": scores,
                                    "auc": {a: scores[a]["ROC-AUC"] for a in ACTIONS},
                                    "trial_ids": {a: pred[model][a]["trial_id"] for a in ACTIONS}})
    target_shift = shift_report(features_only(train), target)
    decisions = {}
    for model in models:
        policy = fit_policy(episodes[model])
        decisions[model] = {"policy": policy, "decision": decide(policy, target_shift["z"])}
    # Decision is durable before outer fitting or label-based evaluation.
    immutable(output / "inner_results.json", episodes)
    immutable(output / "decisions.json", {"target_shift": target_shift, "models": decisions,
              "outer_train_sha256": frame_digest(train), "target_features_sha256": frame_digest(target)})
    pred = trials(train, target, protocol, (protocol, fold, "outer"), models,
                  seed, config, code_id, output / "trials")
    return decisions, pred

def evaluate_outer(decisions, predictions, labels, row_ids):
    """Reporting only: oracle and external metrics never feed back into run_block."""
    labels = np.asarray(labels)
    if len(labels) != len(row_ids) or len(set(row_ids)) != len(row_ids):
        raise ValueError("Invalid evaluation alignment")
    result = {}
    for model, actions in predictions.items():
        if set(actions) != set(ACTIONS) or any(actions[a]["row_ids"] != list(row_ids) for a in ACTIONS):
            raise ValueError("Prediction/label row order mismatch or incomplete action set")
        scores = {a: metrics(labels, actions[a]["predictions"]) for a in ACTIONS}
        oracle = max(ACTIONS, key=lambda a: scores[a]["ROC-AUC"])
        d = decisions[model]["decision"]
        result[model] = {"fixed": scores, "selected": d, "oracle_action": oracle,
                         "oracle_reporting_only": True,
                         "shift_aware": scores[d["shift_aware"]], "without_shift": scores[d["without_shift"]],
                         "primary_delta": scores[d["shift_aware"]]["ROC-AUC"] - scores[d["without_shift"]]["ROC-AUC"],
                         "trial_ids": {a: actions[a]["trial_id"] for a in ACTIONS}}
    return result

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["preflight", "smoke", "run"], default="preflight")
    p.add_argument("--reference-run", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=ROOT / "results/shift")
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS[1:], default=list(PROTOCOLS[1:]))
    p.add_argument("--models", nargs="+", choices=["LightGBM", "TwoTowerMLP"], default=["LightGBM", "TwoTowerMLP"])
    p.add_argument("--folds", type=int, nargs="+", default=[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    return p

def main(argv=None):
    args = parser().parse_args(argv)
    for values in (args.protocols, args.models, args.folds, args.seeds):
        if len(values) != len(set(values)):
            raise ValueError("Duplicate request values")
    if any(f not in range(5) for f in args.folds) or any(s < 0 for s in args.seeds):
        raise ValueError("Invalid folds/seeds")
    if args.reference_run is None:
        from experiments.reference import prepare_reference
        reference = prepare_reference()
    else:
        reference = args.reference_run.resolve()
    root = args.output_dir.resolve()
    legacy_results = (ROOT / "results_v2").resolve()
    if root == legacy_results or legacy_results in root.parents or root in reference.parents:
        raise ValueError("Pilot output must be outside original results_v2 and its ancestors")
    with evaluation_lock(root):
        ref = read(reference / "manifest.json")
        required = {"smoke": False, "n_splits": 5, "max_length": 216,
                    "seq_threshold": .8, "mol_threshold": .8,
                    "lgbm_estimators": 200, "nn_updates": 1000, "batch_size": 128}
        if any(ref["config"].get(k) != v for k, v in required.items()):
            raise ValueError("Reference is not the full-budget v2 protocol fixed for this pilot")
        for name, checksum in ref["environment"]["source_files"].items():
            if file_sha256(ROOT / name) != checksum:
                raise ValueError(f"Frozen v2 source changed: {name}")
        dataset = ROOT / "data/AptaBench_dataset.csv"
        if file_sha256(dataset) != ref["dataset_sha256"]:
            raise ValueError("Reference dataset changed")
        split = read(reference / "splits.json")
        if digest(split) != ref["splits_sha256"]:
            raise ValueError("Reference splits changed")
        data, _, _ = load_dataset(dataset)
        data = data.loc[:, list(TRAIN_COLUMNS)]
        all_ids = set(data.row_id)
        config = dict(ref["config"], device=args.device, smoke=args.stage == "smoke")
        if config["smoke"]:
            config.update(lgbm_estimators=3, nn_updates=2, batch_size=16, candidate_limit=4, max_attempts=12)
        import torch
        if args.stage != "preflight" and "TwoTowerMLP" in args.models and args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        env, git_status = runtime_identity()
        own = {str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p)
               for p in sorted(Path(__file__).parent.glob("*.py"))}
        identity = {"version": VERSION, "config": config, "source_files": own, "environment": env,
                    "reference_manifest_sha256": file_sha256(reference / "manifest.json"),
                    "reference_splits_sha256": file_sha256(reference / "splits.json"),
                    "request": {"protocols": args.protocols, "folds": args.folds,
                                "models": args.models, "seeds": args.seeds}}
        code_id = digest({"pilot": own, "environment": env})
        output = root / digest(identity)[:20]
        output.mkdir(exist_ok=True)
        immutable(output / "manifest.json", identity)
        snapshots = output / "source_snapshot"
        for name in {**env["source_files"], **own}:
            dest = snapshots / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(ROOT / name, dest)
            if file_sha256(dest) != file_sha256(ROOT / name):
                raise ValueError("Snapshot differs")
        execution = output / "executions"
        execution.mkdir(exist_ok=True)
        now = datetime.now(timezone.utc)
        atomic_json(execution / (now.strftime("%Y%m%dT%H%M%S%f") + ".json"),
                    {"stage": args.stage, "started_utc": now.isoformat(), "pid": os.getpid(),
                     "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                     "git_status": git_status,
                     "existing_trials_at_start": len(list(output.glob("**/trials/*.json")))})
        atomic_json(output / "status.json", {"complete": False, "stage": args.stage})
        print(f"Run directory: {output}", flush=True)
        indexed = data.set_index("row_id", drop=False)
        prepared = []
        try:
            for protocol in args.protocols:
                for fold in args.folds:
                    sp = split[protocol][fold]
                    tr_ids, te_ids = sp["train_row_ids"], sp["test_row_ids"]
                    if set(tr_ids) & set(te_ids) or set(tr_ids + te_ids) != all_ids or len(tr_ids)+len(te_ids) != len(all_ids):
                        raise ValueError("Invalid reference partition")
                    train, target = indexed.loc[tr_ids].reset_index(drop=True), indexed.loc[te_ids].reset_index(drop=True)
                    if config["smoke"]:
                        train = stratified_subset(train, min(1., 96 / len(train)), 31415)
                        target = target.iloc[sorted(range(len(target)), key=lambda i: stable_seed(31415, int(target.row_id.iloc[i])))[:64]].reset_index(drop=True)
                    if set(target.label.unique()) != {0, 1}:
                        raise ValueError("Target lacks a class; do not silently resample or skip")
                    print(f"Planning {protocol}/{fold}: train={len(train)}, target={len(target)}", flush=True)
                    plan = inner_plan(train, te_ids)
                    directory = output / f"{protocol}_f{fold}"
                    directory.mkdir(exist_ok=True)
                    immutable(directory / "plan.json", {"outer_train_row_ids": train.row_id.tolist(),
                              "outer_target_row_ids": target.row_id.tolist(), "inner": plan})
                    prepared.append((protocol, fold, train, target, plan, directory))
            expected = len(prepared) * len(args.models) * len(args.seeds) * 40
            immutable(output / "budget.json", {"planned_unique_fits": expected, "inner_episodes": 9,
                       "smoke": config["smoke"], "scientific_results": not config["smoke"]})
            print(f"Preflight complete: {expected} planned fits", flush=True)
            if args.stage == "preflight":
                atomic_json(output / "status.json", {"complete": False, "preflight_complete": True,
                            "training_performed": False, "planned_fits": expected})
                return output
            minimum_free = .25 if config["smoke"] else 3.
            if shutil.disk_usage(output).free < minimum_free * 2**30:
                raise ValueError(f"Need at least {minimum_free} GiB free before training; not a total-space guarantee")
            results = []
            for protocol, fold, train, target, plan, directory in prepared:
                for seed in args.seeds:
                    block = directory / f"seed{seed}"
                    decisions, predictions = run_block(train, features_only(target), plan, protocol, fold,
                            args.models, seed, config, code_id, block)
                    report = evaluate_outer(decisions, predictions, target.label.to_numpy(), target.row_id.tolist())
                    immutable(block / "evaluation.json", report)
                    results.append({"protocol": protocol, "fold": fold, "seed": seed, "models": report})
            for name, checksum in {**env["source_files"], **own}.items():
                if file_sha256(ROOT / name) != checksum:
                    raise ValueError(f"Source changed during execution: {name}")
            if file_sha256(dataset) != ref["dataset_sha256"] or digest(read(reference / "splits.json")) != ref["splits_sha256"]:
                raise ValueError("Reference data/splits changed during execution")
            immutable(output / "results.json", results)
            actual = len(list(output.glob("**/trials/*.json")))
            if actual != expected:
                raise ValueError(f"Coverage mismatch: {actual} != {expected}")
            atomic_json(output / "status.json", {"complete": True, "smoke": config["smoke"],
                        "scientific_results": not config["smoke"], "unique_trials": actual,
                        "finished_utc": datetime.now(timezone.utc).isoformat()})
            print(f"Completed: {actual} fits; smoke={config['smoke']}", flush=True)
            return output
        except BaseException as exc:
            atomic_json(output / "status.json", {"complete": False, "stage": args.stage, "error": str(exc)})
            raise

if __name__ == "__main__":
    main()
