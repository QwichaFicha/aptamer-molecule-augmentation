import numpy as np
import pandas as pd
from tqdm import tqdm

from src.augmenters import generate_exact_budget_augmentation
from src.shift_detection import (
    ShiftAwareAugmentationPolicy,
    ShiftPolicyConfig,
    ShiftScoreConfig,
    compute_shift_report,
    decision_row_from_reports,
)
from src.trainers import train_eval_lgbm


def _unique_embeddings(values, cache):
    unique_values = list(dict.fromkeys(values))
    embs = [cache[v] for v in unique_values if v in cache]
    if not embs:
        return np.zeros((0, 1), dtype=np.float32), 0
    return np.asarray(embs, dtype=np.float32), len(unique_values)


def _adaptive_mode_to_augmenter(mode):
    mapping = {
        "none": "none",
        "sequence": "seq",
        "protein": "seq",
        "molecule": "mol",
        "dual": "dual",
    }
    return mapping.get(mode, "none")


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 7: shift-aware adaptive augmentation with robust detector")

    score_cfg = ShiftScoreConfig(k_values=(1, 3, 5), aggregator="median")
    policy = ShiftAwareAugmentationPolicy(
        ShiftPolicyConfig(
            score_mode="robust_relative",
            low_thresholds={"sequence": 0.12, "molecule": 0.25},
            high_thresholds={"sequence": 0.30, "molecule": 0.60},
            low_budget=1,
            high_budget=4,
            dual_strength_ratio=0.90,
        )
    )

    result_rows = []
    decision_rows = []

    baselines = [
        ("Baseline (x0)", "none", 0),
        ("Fixed SeqAug x1", "seq", 1),
        ("Fixed MolAug x1", "mol", 1),
        ("Fixed MolAug x4", "mol", 4),
        ("Fixed DualAug x1", "dual", 1),
    ]

    for split_name, splits in splits_dict.items():
        for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits, desc=f"Exp 7: {split_name}")):
            train_df = df_dataset.iloc[tr_idx].copy()
            test_df = df_dataset.iloc[va_idx].copy()
            ensure_cache_fn(train_df)
            ensure_cache_fn(test_df)

            seq_train, seq_train_unique = _unique_embeddings(train_df["sequence"], caches["KMER4"])
            seq_test, seq_test_unique = _unique_embeddings(test_df["sequence"], caches["KMER4"])
            mol_train, mol_train_unique = _unique_embeddings(train_df["canonical_smiles"], caches["CHEMBERTA"])
            mol_test, mol_test_unique = _unique_embeddings(test_df["canonical_smiles"], caches["CHEMBERTA"])

            seq_report = compute_shift_report(seq_train, seq_test, config=score_cfg)
            mol_report = compute_shift_report(mol_train, mol_test, config=score_cfg)
            decision = policy.decide({"sequence": seq_report, "molecule": mol_report})

            decision_rows.append(
                decision_row_from_reports(
                    protocol=split_name,
                    fold=fold_idx,
                    modality_reports={"sequence": seq_report, "molecule": mol_report},
                    decision=decision,
                    unique_counts={
                        "sequence": {"train_unique": seq_train_unique, "test_unique": seq_test_unique},
                        "molecule": {"train_unique": mol_train_unique, "test_unique": mol_test_unique},
                    },
                )
            )

            adaptive_mode = _adaptive_mode_to_augmenter(decision["selected_mode"])
            adaptive_budget = int(decision["selected_budget"])
            if adaptive_mode == "none" or adaptive_budget <= 0:
                adaptive_train = train_df
            else:
                adaptive_train = generate_exact_budget_augmentation(
                    train_df,
                    adaptive_mode,
                    adaptive_budget,
                    struct_cache,
                    precomputed_mol_mutants,
                    ensure_cache_fn,
                    mut_seed=seed + fold_idx,
                )

            dsets = {name: (mode, budget) for name, mode, budget in baselines}
            dsets["Shift-Aware Adaptive"] = (adaptive_mode, adaptive_budget)

            for method, (mode, budget) in dsets.items():
                if method == "Shift-Aware Adaptive":
                    cur_tr = adaptive_train
                elif mode == "none" or budget == 0:
                    cur_tr = train_df
                else:
                    cur_tr = generate_exact_budget_augmentation(
                        train_df,
                        mode,
                        budget,
                        struct_cache,
                        precomputed_mol_mutants,
                        ensure_cache_fn,
                        mut_seed=seed + fold_idx,
                    )

                metrics = train_eval_lgbm(cur_tr, test_df, split_name, caches, return_all_metrics=True)
                result_rows.append(
                    {
                        "Protocol": split_name,
                        "Fold": fold_idx,
                        "Method": method,
                        "DetectorMode": decision["selected_mode"],
                        "DetectorBudget": adaptive_budget,
                        "ROC-AUC": metrics["ROC-AUC"],
                        "PR-AUC": metrics["PR-AUC"],
                        "MCC": metrics["MCC"],
                        "F1": metrics["F1"],
                    }
                )

    results_df = pd.DataFrame(result_rows)
    results_df.to_csv("results_exp7_shift_aware.csv", index=False)

    summary_df = (
        results_df.groupby(["Protocol", "Method"])[["ROC-AUC", "PR-AUC", "MCC", "F1"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary_df.to_csv("results_exp7_shift_aware_summary.csv")

    decisions_df = pd.DataFrame(decision_rows)
    decisions_df.to_csv("results_exp7_policy_decisions.csv", index=False)
    print("Saved: results_exp7_shift_aware.csv, results_exp7_shift_aware_summary.csv, results_exp7_policy_decisions.csv")
