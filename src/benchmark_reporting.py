"""Numeric summaries and paired contrasts from the single trial registry."""
import numpy as np
import pandas as pd
from scipy.stats import t

METRICS = ("ROC-AUC", "PR-AUC", "MCC", "F1")


def paired_interval(deltas, test_train_ratios):
    """Approximate corrected-CV interval after averaging seeds within each fold.

    Seeds on the same split are NOT independent test samples. The correction
    (1/k + mean(n_test/n_train)) accounts approximately for overlapping training
    folds. No p-values, equivalence claims or multiplicity-unadjusted discovery.
    """
    values = np.asarray(deltas, dtype=float)
    if len(values) < 2:
        return {"mean_delta": float(values.mean()), "ci_low": None, "ci_high": None, "folds": len(values)}
    se = np.sqrt((1 / len(values) + np.mean(test_train_ratios)) * values.var(ddof=1))
    half = float(t.ppf(0.975, len(values) - 1) * se)
    return {"mean_delta": float(values.mean()), "ci_low": float(values.mean() - half),
            "ci_high": float(values.mean() + half), "folds": len(values)}


def write_fidelity_report(rows, path):
    """Stable column order for both fresh dictionaries and sorted-JSON caches."""
    df = pd.DataFrame(rows)
    df.reindex(sorted(df.columns), axis=1).to_csv(path, index=False)


def summarize(rows, output_dir):
    df = pd.DataFrame(rows)
    if df.empty:
        return
    df = df.reindex(sorted(df.columns), axis=1)
    keys = ["experiment", "section", "protocol", "model", "fraction", "method"]
    df.to_csv(output_dir / "results.csv", index=False, float_format="%.17g")
    summary = df.groupby(keys, dropna=False)[list(METRICS)].agg(["mean", "std", "count"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary.reset_index().to_csv(output_dir / "summary.csv", index=False, float_format="%.17g")
    pairing = ["experiment", "section", "protocol", "model", "fraction", "fold", "seed"]
    baseline = df[df.method == "none"].copy()
    if baseline.duplicated(pairing).any():
        raise ValueError("Ambiguous baseline in trial registry")
    merged = df[df.method != "none"].merge(baseline[pairing + list(METRICS)], on=pairing,
                                          suffixes=("", "_baseline"), validate="many_to_one", how="left")
    if len(merged) and merged[[m + "_baseline" for m in METRICS]].isna().any().any():
        raise ValueError("Missing paired baseline")
    contrasts, raw = [], []
    for _, row in merged.iterrows():
        for metric in METRICS:
            raw.append({**{k: row[k] for k in pairing + ["method"]}, "reference": "none", "metric": metric,
                        "delta": row[metric] - row[metric + "_baseline"],
                        "test_train_ratio": row["n_test"] / row["n_real_train"]})
    # Prespecified sequence-vs-molecule comparison, no best-of-several selection.
    for section in ("alignment", "ratios", "models"):
        section_df = df[df.section == section]
        for ratio in (1, 2, 4):
            seq = section_df[section_df.method == f"seq_paired_filtered_x{ratio}"]
            mol = section_df[section_df.method == f"mol_bioisostere_filtered_x{ratio}"]
            match = seq.merge(mol, on=pairing, suffixes=("_seq", "_mol"), validate="one_to_one")
            for _, row in match.iterrows():
                for metric in METRICS:
                    raw.append({**{k: row[k] for k in pairing}, "method": f"seq_paired_filtered_x{ratio}",
                                "reference": f"mol_bioisostere_filtered_x{ratio}", "metric": metric,
                                "delta": row[metric + "_seq"] - row[metric + "_mol"],
                                "test_train_ratio": row["n_test_seq"] / row["n_real_train_seq"]})
    # Matched-volume modality contrast and content-vs-parent-duplication controls.
    for section in ("alignment_matched", "models_matched", "class_selectivity"):
        subset = df[df.section == section]
        methods = sorted(set(subset.method) - {"none"})
        comparisons = [(m, m + "_duplicate_control") for m in methods if not m.endswith("_duplicate_control")]
        if section != "class_selectivity":
            comparisons.append(("seq_paired_filtered_x1_matched_modalities", "mol_bioisostere_filtered_x1_matched_modalities"))
        for method, reference in comparisons:
            lhs, rhs = subset[subset.method == method], subset[subset.method == reference]
            match = lhs.merge(rhs, on=pairing, suffixes=("_a", "_b"), validate="one_to_one")
            for _, row in match.iterrows():
                for metric in METRICS:
                    raw.append({**{k: row[k] for k in pairing}, "method": method, "reference": reference,
                                "metric": metric, "delta": row[metric + "_a"] - row[metric + "_b"],
                                "test_train_ratio": row["n_test_a"] / row["n_real_train_a"]})
    paired = pd.DataFrame(raw)
    if paired.empty:
        return
    paired.to_csv(output_dir / "paired_deltas.csv", index=False, float_format="%.17g")
    contrast_keys = keys + ["reference", "metric"]
    for identity, group in paired.groupby(contrast_keys, dropna=False):
        per_fold = group.groupby("fold").agg(delta=("delta", "mean"), ratio=("test_train_ratio", "mean"))
        contrasts.append({**dict(zip(contrast_keys, identity)), **paired_interval(per_fold.delta, per_fold.ratio),
                          "seeds": group.seed.nunique(), "interval": "approximate_corrected_CV_95_percent"})
    pd.DataFrame(contrasts).to_csv(output_dir / "paired_summary.csv", index=False, float_format="%.17g")
