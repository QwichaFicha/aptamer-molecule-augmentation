import numpy as np
import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 1: low-data benchmark (5% - 100%)")

    fractions = [0.05, 0.10, 0.25, 0.50, 1.00]

    seq_methods = ["Baseline", "Random (4nt)", "GC-Preserving (4nt)", "Paired (4nt)"]
    for split_name, splits in splits_dict.items():
        low_data_res = {m: {f: [] for f in fractions} for m in seq_methods}
        for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits, desc=f"Exp 1.1 (Seq): {split_name}")):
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

        summary_seq = []
        for frac in fractions:
            row = {"Train %": f"{int(frac * 100)}%"}
            for m in seq_methods: row[m] = f"{np.mean(low_data_res[m][frac]):.4f} ± {np.std(low_data_res[m][frac]):.4f}"
            summary_seq.append(row)
        print(f"\nResults Table (Sequence Augmentation): {split_name}")
        df_out = pd.DataFrame(summary_seq).set_index("Train %")
        print(df_out.to_string())
        df_out.to_csv(f"results_exp1_seq_{split_name}.csv")

    mol_methods = ["Baseline", "Random-SMILES", "Bioisostere", "Bioisostere-Filtered"]
    splits_mol = splits_dict["Molecule-Disjoint"]
    low_data_mol_res = {m: {f: [] for f in fractions} for m in mol_methods}

    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 1.2 (Mol): Molecule-Disjoint")):
        train_full = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_full)
        ensure_cache_fn(test_df)

        for frac in fractions:
            train_sub = train_full.copy() if frac == 1.00 else train_full.sample(n=max(20, int(len(train_full) * frac)),
                                                                                 random_state=seed + fold_idx).copy()
            dsets = {
                "Baseline": train_sub,
                "Random-SMILES": generate_exact_budget_augmentation(train_sub, "mol", 1, struct_cache,
                                                                    precomputed_mol_mutants, ensure_cache_fn,
                                                                    mol_strategy="smiles_random",
                                                                    mut_seed=seed + fold_idx),
                "Bioisostere": generate_exact_budget_augmentation(train_sub, "mol", 1, struct_cache,
                                                                  precomputed_mol_mutants, ensure_cache_fn,
                                                                  mol_strategy="bioisostere_all",
                                                                  mut_seed=seed + fold_idx),
                "Bioisostere-Filtered": generate_exact_budget_augmentation(train_sub, "mol", 1, struct_cache,
                                                                           precomputed_mol_mutants, ensure_cache_fn,
                                                                           mol_strategy="bioisostere_filtered",
                                                                           mut_seed=seed + fold_idx)
            }
            for m_name, d_tr in dsets.items():
                auc = train_eval_lgbm(d_tr, test_df, "Molecule-Disjoint", caches)
                low_data_mol_res[m_name][frac].append(auc)

    summary_mol = []
    for frac in fractions:
        row = {"Train %": f"{int(frac * 100)}%"}
        for m in mol_methods: row[
            m] = f"{np.mean(low_data_mol_res[m][frac]):.4f} ± {np.std(low_data_mol_res[m][frac]):.4f}"
        summary_mol.append(row)
    print(f"\nResults Table (Molecule Augmentation): Molecule-Disjoint")
    df_mol_out = pd.DataFrame(summary_mol).set_index("Train %")
    print(df_mol_out.to_string())
    df_mol_out.to_csv("results_exp1_mol_Molecule-Disjoint.csv")