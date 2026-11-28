"""Held-out evaluation, called only after all parent selections are committed."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef

from .io_utils import ARMS, MODES, SEEDS, committed, csv_save, read, save
from src.benchmark_data import pair_key, sequence_key

FAR = 0.6742001070090957
NEAR = 0.7391304347826086
METRICS = ("roc_auc", "average_precision", "f1", "mcc")


def metrics(labels, predictions):
    if len(labels) == 0:
        return dict.fromkeys(METRICS)
    both = len(np.unique(labels)) == 2
    return {
        "roc_auc": float(roc_auc_score(labels, predictions)) if both else None,
        "average_precision": float(average_precision_score(labels, predictions)) if both else None,
        "f1": float(f1_score(labels, predictions >= .5, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predictions >= .5)) if both else None,
    }


def evaluate_block(train, test, selection, folder, sequences, similarity):
    positions = {s: i for i, s in enumerate(sequences)}
    train_positions = [positions[s] for s in sorted(set(train.sequence))]
    test_positions = [positions[s] for s in test.sequence]
    nearest = similarity[np.ix_(test_positions, train_positions)].max(axis=1)
    table = test.copy()
    table["similarity_to_real_train"] = nearest
    table["level"] = np.where(nearest < FAR, "far", np.where(nearest >= NEAR, "near", "middle"))
    pair_keys = [pair_key(row) for row in test.to_dict("records")]
    sequence_keys = [sequence_key(s) for s in test.sequence]
    train_pairs = {pair_key(row) for row in train.to_dict("records")}
    train_sequences = {sequence_key(s) for s in train.sequence}
    original_pair_hit = np.array([key in train_pairs for key in pair_keys])
    original_sequence_hit = np.array([key in train_sequences for key in sequence_keys])
    union_pair_hit, union_sequence_hit = original_pair_hit.copy(), original_sequence_hit.copy()
    audit = {"original_train": {"test_rows_exact_pair": int(original_pair_hit.sum()),
                                "test_rows_exact_sequence_UT_normalized": int(original_sequence_hit.sum())}}
    for arm in ARMS:
        pred = pd.read_csv(folder/(arm+"_predictions.csv"), float_precision="round_trip")
        assert pred.row_id.tolist() == test.row_id.tolist()
        assert np.isfinite(pred.prediction).all() and pred.prediction.between(0, 1).all()
        table[arm] = pred.prediction.to_numpy()
        if arm == "Baseline":
            continue
        extra = pd.read_csv(folder/(arm+"_used.csv"), float_precision="round_trip")
        assert len(extra) == sum(selection["budget"].values())
        extra_pairs = {pair_key(row) for row in extra.to_dict("records")}
        extra_sequences = {sequence_key(s) for s in extra.sequence}
        pair_hit = np.array([key in extra_pairs for key in pair_keys])
        seq_hit = np.array([key in extra_sequences for key in sequence_keys])
        union_pair_hit |= pair_hit
        union_sequence_hit |= seq_hit
        audit[arm] = {"test_rows_exact_synthetic_pair": int(pair_hit.sum()),
                      "test_rows_exact_synthetic_sequence_UT_normalized": int(seq_hit.sum())}
    # A shared sensitivity mask for every arm. Never changes selected parents or fitted models.
    table["exact_pair_collision_any_arm"] = union_pair_hit
    table["exact_sequence_collision_any_arm"] = union_sequence_hit
    cells = []
    masks = {"published": np.ones(len(table), dtype=bool),
             "no_exact_pair_any_arm": ~union_pair_hit,
             "no_exact_sequence_any_arm": ~union_sequence_hit}
    for subset, mask in masks.items():
        for level in ("all", "far", "middle", "near"):
            rows = table.loc[mask & (True if level == "all" else table.level.eq(level))]
            base = metrics(rows.label.to_numpy(), rows.Baseline.to_numpy())
            for arm in ARMS:
                values = metrics(rows.label.to_numpy(), rows[arm].to_numpy())
                cells.append(dict(fold=selection["fold"], seed=selection["seed"], subset=subset,
                                  level=level, arm=arm, rows=len(rows), aptamers=rows.sequence.nunique(),
                                  positive=int(rows.label.sum()), negative=int(rows.label.eq(0).sum()),
                                  **values, gain_roc_auc=None if values["roc_auc"] is None
                                  else values["roc_auc"]-base["roc_auc"]))
    checksum = csv_save(folder/"evaluated_predictions.csv", table)
    return {"fold":selection["fold"], "seed":selection["seed"], "cells":cells,
            "collisions":audit, "sensitivity_masks_union_across_all_arms":True,
            "files":{"evaluated_predictions.csv":checksum}}


def contrasts(cells):
    index = ["fold", "seed", "subset", "level"]
    pivot = cells.pivot(index=index, columns="arm", values="roc_auc")
    output = []
    for mode in MODES:
        for control in ("Baseline", f"ordinary_{mode}", f"random_{mode}"):
            directed = f"directed_{mode}"
            part = (pivot[directed]-pivot[control]).rename("delta_roc_auc").reset_index()
            part["directed"] = directed
            part["control"] = control
            output.append(part)
    return pd.concat(output, ignore_index=True)


def signflip_pvalue(values):
    """Descriptive exact two-sided fold-level sign-flip test; tiny n, no iid seed claim."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    observed = abs(values.mean())
    permuted = np.abs(np.array(list(product((-1, 1), repeat=len(values)))) @ values / len(values))
    return float(np.mean(permuted >= observed-1e-14))


def summarize(root, smoke=False):
    cells, finished, diagnostics, collisions = [], [], [], []
    for fold in range(5):
        for seed in SEEDS:
            folder = root/f"fold{fold}"/f"seed{seed}"
            info = committed(folder, folder/"complete.json")
            if info is None:
                continue
            assert info["fold"] == fold and info["seed"] == seed and info["smoke"] == smoke
            evaluation = committed(folder, folder/"evaluation.json")
            finished.append([fold, seed])
            cells.extend(evaluation["cells"])
            selection = read(folder/"selection.json")
            diagnostics.extend(dict(fold=fold, seed=seed, arm=arm, **values)
                               for arm, values in selection["selection_diagnostics"].items())
            collisions.extend(dict(fold=fold, seed=seed, arm=arm, **values)
                              for arm, values in evaluation["collisions"].items())
    if not cells:
        raise ValueError("No completed blocks to summarize.")
    frame = pd.DataFrame(cells)
    files = {}
    def emit(name, value):
        files[name] = csv_save(root/name, value)
    emit("metrics_by_fold_seed.csv", frame)
    paired = contrasts(frame)
    emit("contrasts_by_fold_seed.csv", paired)
    # Only folds with all three seeds enter the main aggregate. Partial results remain explicit.
    complete_folds = [f for f in range(5) if all([f, s] in finished for s in SEEDS)]
    full = frame[frame.fold.isin(complete_folds)]
    keys = ["subset", "level", "arm"]
    folds = full.groupby(["fold", *keys], as_index=False)[[*METRICS, "gain_roc_auc"]].mean()
    emit("metrics_seed_averaged_by_fold.csv", folds)
    overall = folds.groupby(keys, as_index=False).agg(mean_auc=("roc_auc", "mean"),
        std_auc_across_folds=("roc_auc", "std"), available_folds=("roc_auc", "count"),
        mean_gain=("gain_roc_auc", "mean"), mean_average_precision=("average_precision", "mean"),
        mean_f1=("f1", "mean"), mean_mcc=("mcc", "mean"))
    emit("summary_metrics.csv", overall)
    contrast_keys = ["subset", "level", "directed", "control"]
    paired_full = paired[paired.fold.isin(complete_folds)]
    fold_deltas = paired_full.groupby(["fold", *contrast_keys], as_index=False).delta_roc_auc.mean()
    emit("contrasts_seed_averaged_by_fold.csv", fold_deltas)
    summaries = []
    for key, group in fold_deltas.groupby(contrast_keys):
        values = group.delta_roc_auc.dropna()
        summaries.append(dict(zip(contrast_keys, key), available_folds=len(values),
                              mean_delta=None if values.empty else float(values.mean()),
                              positive_folds=int(values.gt(0).sum()),
                              descriptive_signflip_p=signflip_pvalue(values)))
    emit("summary_contrasts.csv", pd.DataFrame(summaries, columns=[*contrast_keys, "available_folds",
         "mean_delta", "positive_folds", "descriptive_signflip_p"]))
    emit("parent_selection_diagnostics.csv", pd.DataFrame(diagnostics))
    emit("collision_audit.csv", pd.DataFrame(collisions))
    status = {"smoke":smoke, "completed_blocks":finished, "expected_blocks":15,
              "complete":len(finished)==15, "folds_with_all_three_seeds":complete_folds,
              "far_folds_expected":3, "files":files,
              "interpretation":"Existing observed data; exploratory method validation. Seeds are not independent folds."
              " No claim of method efficacy until full paired contrasts and sensitivity results are assessed."}
    save(root/"status.json", status)
    print(f"{'SMOKE' if smoke else 'RUN'}: completed {len(finished)}/15 blocks, {len(finished)*7} fits.", flush=True)
