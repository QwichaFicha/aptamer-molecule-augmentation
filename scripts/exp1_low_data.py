import numpy as np
import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 1: low-data benchmark (5% - 100%)")

    fractions = [0.05, 0.10, 0.25, 0.50, 1.00]
    methods = ["Baseline", "Random (4nt)", "GC-Preserving (4nt)", "Paired (4nt)"]

    for split_name, splits in splits_dict.items():
        low_data_res = {m: {f: [] for f in fractions} for m in methods}
        for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits, desc=f"Exp 1: {split_name}")):
            train_full = df_dataset.iloc[tr_idx].copy()
            test_df = df_dataset.iloc[va_idx].copy()
            ensure_cache_fn(train_full)
            ensure_cache_fn(test_df)

            for frac in fractions:
                train_sub = train_full.copy() if frac == 1.00 else train_full.sample(
                    n=max(20, int(len(train_full) * frac)), random_state=seed + fold_idx).copy()
                dsets = {
                    "Baseline": train_sub,
                    "Random (4nt)": generate_exact_budget_augmentation(train_sub, "seq", 1, struct_cache,
                                                                       precomputed_mol_mutants, ensure_cache_fn,
                                                                       seq_strategy="random", mut_seed=seed + fold_idx),
                    "GC-Preserving (4nt)": generate_exact_budget_augmentation(train_sub, "seq", 1, struct_cache,
                                                                              precomputed_mol_mutants, ensure_cache_fn,
                                                                              seq_strategy="gc_preserving",
                                                                              mut_seed=seed + fold_idx),
                    "Paired (4nt)": generate_exact_budget_augmentation(train_sub, "seq", 1, struct_cache,
                                                                       precomputed_mol_mutants, ensure_cache_fn,
                                                                       seq_strategy="paired_filtered",
                                                                       mut_seed=seed + fold_idx)
                }
                for m_name, d_tr in dsets.items():
                    auc = train_eval_lgbm(d_tr, test_df, split_name, caches)
                    low_data_res[m_name][frac].append(auc)

        summary = []
        for frac in fractions:
            row = {"Train %": f"{int(frac * 100)}%"}
            for m in methods: row[m] = f"{np.mean(low_data_res[m][frac]):.4f} ± {np.std(low_data_res[m][frac]):.4f}"
            summary.append(row)
        print(f"\nResults Table: {split_name}")
        df_out = pd.DataFrame(summary).set_index("Train %")
        print(df_out.to_string())
        df_out.to_csv(f"results_exp1_{split_name}.csv")