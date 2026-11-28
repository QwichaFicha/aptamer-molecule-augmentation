"""Single audited execution path for experiments 1--6 (pipeline v2)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata
import json
import platform
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

from src.benchmark_data import (PROTOCOLS, LeakageGuard, audit_original_splits, build_splits, digest,
                                entity_groups, file_sha256, load_dataset, pair_key, stratified_subset)
from src.benchmark_augmentation import augment, stable_seed
from src.benchmark_reporting import summarize, write_fidelity_report

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("LightGBM", "TwoTowerMLP", "CNNDualEncoder", "CrossAttention")
PIPELINE_VERSION = "2.0"


@dataclass(frozen=True)
class Condition:
    mode: str = "none"
    ratio: int = 0
    seq_strategy: str = "paired_filtered"
    mol_strategy: str = "bioisostere_filtered"
    fraction: float = 1.0
    class_filter: str = "both"
    matched_class: bool = False
    duplicate_matched: bool = False
    matched_modalities: bool = False

    @property
    def name(self):
        if self.mode == "none":
            return "none"
        transformation = {"seq": self.seq_strategy, "mol": self.mol_strategy,
                          "dual": self.seq_strategy + "+" + self.mol_strategy, "duplicate": "unmodified"}[self.mode]
        suffix = ""
        if self.matched_class:
            suffix = "_matched_" + self.class_filter + ("_duplicate_control" if self.duplicate_matched else "")
        if self.matched_modalities:
            suffix = "_matched_modalities" + ("_duplicate_control" if self.duplicate_matched else "")
        return f"{self.mode}_{transformation}_x{self.ratio}{suffix}"


def core_conditions():
    return [Condition(), Condition("duplicate", 1),
            *[Condition("seq", 1, seq_strategy=s) for s in ("random", "gc_preserving", "paired_filtered")],
            *[Condition("mol", 1, mol_strategy=s) for s in ("smiles_random", "bioisostere_all", "bioisostere_filtered")],
            Condition("dual", 1)]


def experiment_plan(experiments, protocols, models):
    """Declared before evaluation; no selection on outer scores anywhere."""
    plan = []
    def add(exp, section, conditions, allowed_models=("LightGBM",)):
        for protocol in protocols:
            for model in allowed_models:
                if model not in models:
                    continue
                for c in conditions:
                    plan.append((exp, section, protocol, model, c))
    if 1 in experiments:
        add(1, "low_data", [replace(c, fraction=f) for f in (0.05, 0.1, 0.25, 0.5, 1.0) for c in core_conditions()])
    if 2 in experiments:
        add(2, "alignment", core_conditions())
        add(2, "alignment_matched", [Condition(), *[
            Condition(mode, 1, matched_modalities=True, duplicate_matched=dup)
            for mode in ("seq", "mol", "dual") for dup in (False, True)]])
    if 3 in experiments:
        add(3, "fidelity", [*core_conditions(), Condition("seq", 1, seq_strategy="paired_all"),
                             Condition("seq", 1, seq_strategy="structure_breaking"), Condition("mol", 1, mol_strategy="breaking")])
    if 4 in experiments:
        add(4, "ablation", [Condition(), Condition("duplicate", 1),
                             *[Condition("seq", 1, seq_strategy=s) for s in ("random", "gc_preserving", "paired_all", "structure_breaking")],
                             Condition("mol", 1, mol_strategy="breaking")])
    if 5 in experiments:
        add(5, "ratios", [Condition(), *[Condition(mode, ratio) for mode in ("seq", "mol", "dual", "duplicate") for ratio in (1, 2, 4)]])
        add(5, "class_selectivity", [Condition(), *[
            Condition(mode, 1, class_filter=cl, matched_class=True, duplicate_matched=dup)
            for mode in ("seq", "mol") for cl in ("positive_only", "negative_only", "both") for dup in (False, True)]])
    if 6 in experiments:
        add(6, "models", [Condition(), Condition("duplicate", 1), *[
            Condition(mode, ratio) for mode in ("seq", "mol", "dual") for ratio in (1, 4)]], MODEL_NAMES)
        add(6, "models_matched", [Condition(), *[
            Condition(mode, 1, matched_modalities=True, duplicate_matched=dup)
            for mode in ("seq", "mol", "dual") for dup in (False, True)]], MODEL_NAMES)
    return plan


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def environment_manifest():
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "rdkit", "ViennaRNA", "lightgbm", "torch", "transformers"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    def git(*args):
        p = subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)
        return p.stdout.strip() if p.returncode == 0 else None
    code = {str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p)
            for folder in (ROOT / "src", ROOT / "experiments") for p in sorted(folder.rglob("*.py"))}
    code["run_all.py"] = file_sha256(ROOT / "run_all.py")
    code["configs/benchmark.json"] = file_sha256(ROOT / "configs/benchmark.json")
    import torch
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages,
            "installed_distributions": sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
            "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
            "code_sha256": digest(code), "source_files": code, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def fidelity_summary(extra):
    result = []
    if not len(extra):
        return result
    for typ, rows in extra.groupby("type"):
        for metric in ("hamming", "bp_distance", "delta_mfe", "structure_similarity", "tanimoto", "delta_mw", "delta_logp"):
            if metric not in rows:
                continue
            values = rows[metric].dropna()
            if not len(values):
                continue
            result.append({"type": typ, "metric": metric, "count": len(values), "mean": float(values.mean()),
                           "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                           "min": float(values.min()), "max": float(values.max()),
                           "q25": float(values.quantile(0.25)), "median": float(values.median()),
                           "q75": float(values.quantile(0.75))})
    return result


def validate_cached_trial(path, trial_config):
    from src.benchmark_models import metrics
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["trial_config"] != trial_config or result["trial_id"] != digest(trial_config):
        raise ValueError("Trial identity mismatch")
    for filename, expected in result["artifact_hashes"].items():
        # Manifest filenames must be local siblings, not arbitrary paths.
        if Path(filename).name != filename or file_sha256(path.parent / filename) != expected:
            raise ValueError(f"Corrupted trial artifact: {filename}")
    predictions = pd.read_csv(path.with_suffix(".predictions.csv"))
    recalculated = metrics(predictions.label, predictions.prediction)
    if any(abs(recalculated[k] - result["metrics"][k]) > 1e-12 for k in recalculated):
        raise ValueError("Stored metrics disagree with saved predictions")
    return result


def materialize_training(train, condition, seed, guard, config):
    c = condition
    args = dict(seq_strategy=c.seq_strategy, mol_strategy=c.mol_strategy, seed=seed, guard=guard,
                candidate_limit=config["candidate_limit"], max_attempts=config["max_attempts"])
    if not c.matched_class and not c.matched_modalities:
        return augment(train, c.mode, c.ratio, class_filter=c.class_filter, **args)
    if c.matched_modalities:
        variants = {mode: augment(train, mode, c.ratio, class_filter="both", **args) for mode in ("seq", "mol", "dual")}
        selected = c.mode
    else:
        variants = {cl: augment(train, c.mode, c.ratio, class_filter=cl, **args)
                    for cl in ("positive_only", "negative_only", "both")}
        selected = c.class_filter
    budget = min(len(value[2]) for value in variants.values())
    _, stats, accepted = variants[selected]
    if len(accepted):
        accepted = accepted.sample(n=budget, random_state=stable_seed(seed, "matched", selected)).copy()
    if c.duplicate_matched and len(accepted):
        parents = train.set_index("row_id", drop=False)
        accepted = parents.loc[accepted.parent_row_id].reset_index(drop=True).copy()
        accepted["parent_row_id"] = accepted.row_id
        accepted["is_synthetic"] = True
    original = train.copy()
    original["is_synthetic"], original["parent_row_id"] = False, original.row_id
    result = pd.concat([original, accepted], ignore_index=True) if len(accepted) else original
    stats = dict(stats, accepted_before_matching=stats["accepted_rows"], accepted_rows=budget,
                 matched_budget=budget, matched_budget_available=budget > 0,
                 duplicate_control=c.duplicate_matched, realized_ratio=budget / len(train),
                 added_positive=int(accepted.label.sum()) if len(accepted) else 0,
                 added_negative=int((accepted.label == 0).sum()) if len(accepted) else 0,
                 unfilled_budget=stats["requested_rows"] - budget,
                 acceptance_per_attempted_pair=budget / max(1, stats["attempted_pairs"]),
                 unique_added_pairs=len(set(map(pair_key, accepted.to_dict("records")))) if len(accepted) else 0,
                 unique_added_sequences=accepted.sequence.nunique() if len(accepted) else 0,
                 unique_added_molecules=accepted.canonical_smiles.nunique() if len(accepted) else 0,
                 parents_with_accepted=accepted.parent_row_id.nunique() if len(accepted) else 0)
    return result, stats, accepted


@contextmanager
def evaluation_lock(output_dir):
    """Fail rather than let simultaneous writers overwrite trial artifacts."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / ".pipeline.lock"
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise RuntimeError(f"Evaluation already locked: {lock}. If the prior process crashed, "
                           "verify it has stopped before removing this specific lock file.") from exc
    try:
        with handle:
            json.dump({"pid": os.getpid(), "host": platform.node()}, handle)
        yield
    finally:
        lock.unlink()


def run_benchmark(args):
    with evaluation_lock(args.output_dir):
        return _run_benchmark(args)


def _run_benchmark(args):
    from src.benchmark_models import fit_predict, metrics, features
    import torch
    dataset = Path(args.dataset).resolve()
    experiments = list(range(1, 7)) if args.exp == "all" else [int(args.exp)]
    seeds = args.seeds if args.seeds is not None else ([args.seed] if args.seed is not None else [42, 43, 44])
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct")
    if len(set(args.protocols)) != len(args.protocols) or len(set(args.models)) != len(args.models):
        raise ValueError("Protocol and model selections must not contain duplicates")
    config = {"max_length": args.max_length, "n_splits": args.n_splits, "split_seed": args.split_seed,
              "seq_threshold": args.seq_threshold, "mol_threshold": args.mol_threshold,
              "lgbm_estimators": args.lgbm_estimators, "nn_updates": args.nn_updates,
              "batch_size": args.batch_size, "threads": args.threads,
              "device": ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device,
              "candidate_limit": 16, "max_attempts": 128, "smoke": args.smoke,
              "representation": "onehot6_explicit_type_216_or_configured_length+Morgan_r2_1024",
              "threshold": 0.5, "class_weight": "balanced_total_class_mass",
              "training_budget": "fixed_updates_no_early_stopping", "split_policy": "v2_rebuild",
              "heldout_use": "covariates_only_for_collision_rejection_and_prediction; labels_only_for_metrics"}
    if args.smoke:
        config.update(lgbm_estimators=5, nn_updates=2, candidate_limit=4, max_attempts=12)
        seeds = [seeds[0]]
    if any(config[k] < 1 for k in ("lgbm_estimators", "nn_updates", "threads", "max_length")) or config["batch_size"] < 2:
        raise ValueError("Budgets/threads/length must be positive; batch_size >= 2")
    print("Validating input and auditing original splits...", flush=True)
    df, audit, original = load_dataset(dataset, max_length=config["max_length"])
    audit["original_splits"] = audit_original_splits(original, dataset.parent)
    print(f"Retained {len(df)}/{audit['raw_rows']} interactions; clustering entities...", flush=True)
    groups = entity_groups(df, config["seq_threshold"], config["mol_threshold"])
    splits, fold_stats = build_splits(df, groups, config["n_splits"], config["split_seed"])
    serialized_splits = {p: [{"fold": i, "train_idx": tr.tolist(), "test_idx": te.tolist(),
                              "train_row_ids": df.iloc[tr].row_id.tolist(), "test_row_ids": df.iloc[te].row_id.tolist()}
                             for i, (tr, te) in enumerate(values)] for p, values in splits.items()}
    env = environment_manifest()
    identity = {"pipeline": PIPELINE_VERSION, "config": config, "dataset_sha256": audit["dataset_sha256"],
                "splits_sha256": digest(serialized_splits), "environment": env}
    run_id = digest(identity)[:20]
    output = Path(args.output_dir).resolve() / run_id
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "manifest.json", {**identity, "run_id": run_id})
    with zipfile.ZipFile(output / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in env["source_files"]:
            archive.write(ROOT / relative, relative)
    atomic_json(output / "audit.json", audit)
    atomic_json(output / "splits.json", serialized_splits)
    pd.DataFrame(fold_stats).to_csv(output / "fold_statistics.csv", index=False)
    df.to_csv(output / "clean_dataset.csv", index=False)
    pd.DataFrame({"row_id": df.row_id, **groups}).to_csv(output / "groups.csv", index=False)
    print(f"Run directory: {output}", flush=True)
    if args.audit_only:
        atomic_json(output / "audit_status.json", {"complete": True, "training_performed": False})
        return output
    folds = [0] if args.smoke else (args.folds if args.folds is not None else list(range(args.n_splits)))
    if len(set(folds)) != len(folds) or any(i < 0 or i >= args.n_splits for i in folds):
        raise ValueError("Fold IDs must be unique and within the configured split count")
    plan = experiment_plan(experiments, args.protocols, args.models)
    if not plan:
        raise ValueError("Requested experiment/model selection has no trials")
    plan_json = [{"experiment": e, "section": sec, "protocol": p, "model": m, **asdict(c), "method": c.name}
                 for e, sec, p, m, c in plan]
    request = {"experiments": experiments, "seeds": seeds, "folds": folds, "plan": plan_json}
    request_id = digest(request)[:16]
    reports = output / "reports" / request_id
    reports.mkdir(parents=True, exist_ok=True)
    atomic_json(reports / "plan.json", request)
    atomic_json(reports / "status.json", {"complete": False, "smoke": args.smoke})
    trials_dir = output / "trials"
    trials_dir.mkdir(exist_ok=True)
    # Iterate folds first so guards, entity pools and training data can be reused.
    results, evaluated, materialized = [], {}, {}
    try:
        for protocol in args.protocols:
            for fold in folds:
                tr_idx, te_idx = splits[protocol][fold]
                full, test = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
                guard = LeakageGuard(test.drop(columns="label"), protocol, args.seq_threshold, args.mol_threshold)
                if any(guard.rejection(row) for row in full.to_dict("records")):
                    raise AssertionError("Constructed split violates leakage guard")
                materialized.clear()
                for seed in seeds:
                    materialized.clear()
                    for exp, section, p, model, condition in plan:
                        if p != protocol:
                            continue
                        c = replace(condition, fraction=min(condition.fraction, 0.02)) if args.smoke else condition
                        trial_config = {"run_id": run_id, "protocol": protocol, "fold": fold, "seed": seed,
                                        "model": model, "condition": asdict(c)}
                        trial_id = digest(trial_config)
                        result_path = trials_dir / f"{trial_id}.json"
                        if trial_id in evaluated:
                            result = evaluated[trial_id]
                        elif result_path.exists():
                            result = validate_cached_trial(result_path, trial_config)
                            evaluated[trial_id] = result
                        else:
                            train = stratified_subset(full, c.fraction, stable_seed(args.split_seed, protocol, fold, "subset"))
                            aug_seed = stable_seed(seed, protocol, fold, "augmentation")
                            material_key = digest({"condition": asdict(c), "seed": seed})
                            if material_key not in materialized:
                                materialized[material_key] = materialize_training(train, c, aug_seed, guard, config)
                            augmented, stats, extra = materialized[material_key]
                            model_seed = stable_seed(seed, protocol, fold, "model")
                            predictions, training = fit_predict(augmented, test.drop(columns="label"), model, model_seed, config)
                            scores = metrics(test.label.to_numpy(), predictions)
                            prediction_file = trials_dir / f"{trial_id}.predictions.csv"
                            pd.DataFrame({"row_id": test.row_id.to_numpy(), "label": test.label.to_numpy(),
                                          "prediction": predictions}).to_csv(prediction_file, index=False, float_format="%.17g")
                            augmentation_file = trials_dir / f"{trial_id}.augmentation.csv"
                            # No measured pKd/buffer metadata is inherited as evidence for synthetic interactions.
                            saved_columns = [k for k in ("parent_row_id", "sequence", "type", "canonical_smiles", "label",
                                                         "is_synthetic", "hamming", "bp_distance", "delta_mfe",
                                                         "structure_similarity", "tanimoto", "delta_mw", "delta_logp") if k in extra]
                            if len(extra):
                                extra[saved_columns].to_csv(augmentation_file, index=False, float_format="%.17g")
                            else:
                                pd.DataFrame(columns=["parent_row_id", "sequence", "type", "canonical_smiles", "label"]).to_csv(augmentation_file, index=False)
                            seq_feat, mol_feat = features(augmented, config["max_length"])
                            joined = np.concatenate([seq_feat.reshape(len(augmented), -1), mol_feat], axis=1)
                            stats = dict(stats, unique_model_inputs=int(len(np.unique(joined, axis=0))))
                            result = {"trial_id": trial_id, "trial_config": trial_config, "metrics": scores,
                                      "fidelity": fidelity_summary(extra),
                                      "augmentation": stats, "training": training, "n_real_train": len(train), "n_test": len(test),
                                      "train_row_ids": train.row_id.tolist(), "augmentation_seed": aug_seed, "model_seed": model_seed,
                                      "artifact_hashes": {f.name: file_sha256(f) for f in (prediction_file, augmentation_file)}}
                            atomic_json(result_path, result)  # completion marker is written last
                            evaluated[trial_id] = result
                            print(f"Exp{exp} {protocol} fold={fold} seed={seed} {model} {c.name}: "
                                  f"AUC={scores['ROC-AUC']:.4f} added={stats['accepted_rows']}", flush=True)
                        results.append({"experiment": exp, "section": section, "protocol": protocol, "model": model,
                                        "fraction": condition.fraction, "effective_fraction": c.fraction, "method": c.name,
                                        "fold": fold, "seed": seed, "trial_id": trial_id, "n_real_train": result["n_real_train"],
                                        "n_test": result["n_test"], **result["metrics"],
                                        "accepted_rows": result["augmentation"]["accepted_rows"],
                                        **{"augmentation_" + k: v for k, v in result["augmentation"].items()}})
        if any(file_sha256(ROOT / name) != sha for name, sha in env["source_files"].items()):
            raise RuntimeError("Source changed while evaluation was running; results must not be mixed")
        summarize(results, reports)
        fidelity_rows = []
        for trial_id in sorted(evaluated):
            result = evaluated[trial_id]
            for row in result["fidelity"]:
                fidelity_rows.append({"trial_id": trial_id, "protocol": result["trial_config"]["protocol"],
                                      "fold": result["trial_config"]["fold"], "seed": result["trial_config"]["seed"], **row})
        write_fidelity_report(fidelity_rows, reports / "fidelity_summary.csv")
    except BaseException as exc:
        pd.DataFrame(results).to_csv(reports / "partial_results.csv", index=False)
        atomic_json(reports / "status.json", {"complete": False, "error": str(exc), "smoke": args.smoke})
        raise
    atomic_json(reports / "status.json", {"complete": True, "smoke": args.smoke, "rows": len(results),
                                          "unique_trials": len({r['trial_id'] for r in results}),
                                          "full_five_fold": len(folds) == 5 and args.n_splits == 5,
                                          "seeds": seeds, "finished_utc": datetime.now(timezone.utc).isoformat()})
    print(f"Completed requested {'SMOKE CHECK' if args.smoke else 'evaluation'}: {reports}", flush=True)
    return reports
