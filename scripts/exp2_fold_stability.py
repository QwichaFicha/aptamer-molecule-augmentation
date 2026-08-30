import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 2: per-fold stability breakdown")

    for split_name, splits in splits_dict.items():
        rows = []
        for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits, desc=f"Exp 2: {split_name}")):
            train_df = df_dataset.iloc[tr_idx].copy()
            test_df = df_dataset.iloc[va_idx].copy()
            ensure_cache_fn(train_df)
            ensure_cache_fn(test_df)

            dsets = {
                "Baseline": train_df,
                "Random (4nt)": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                   precomputed_mol_mutants, ensure_cache_fn,
                                                                   seq_strategy="random", mut_seed=seed + fold_idx),
                "GC-Preserving (4nt)": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                          precomputed_mol_mutants, ensure_cache_fn,
                                                                          seq_strategy="gc_preserving",
                                                                          mut_seed=seed + fold_idx),
                "Paired (4nt)": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                   precomputed_mol_mutants, ensure_cache_fn,
                                                                   seq_strategy="paired_filtered",
                                                                   mut_seed=seed + fold_idx)
            }
            for name, d_tr in dsets.items():
                auc = train_eval_lgbm(d_tr, test_df, split_name, caches)
                rows.append({"Split": split_name, "Fold": f"Fold {fold_idx}", "Method": name, "ROC-AUC": auc})

        df_out = pd.DataFrame(rows).pivot(index=["Split", "Fold"], columns="Method", values="ROC-AUC")
        print(f"\nFold Breakdown Table: {split_name}")
        print(df_out.to_string())
        df_out.to_csv(f"results_exp2_{split_name}.csv")

    splits_mol = splits_dict["Molecule-Disjoint"]
    mol_rows = []
    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 2.2 (Mol Folds): Molecule-Disjoint")):
        train_df = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_df)
        ensure_cache_fn(test_df)

        dsets = {
            "Baseline": train_df,
            "Bioisostere": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache,
                                                              precomputed_mol_mutants, ensure_cache_fn,
                                                              mol_strategy="bioisostere_all",
                                                              mut_seed=seed + fold_idx),
            "Bioisostere-Filtered": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache,
                                                                       precomputed_mol_mutants, ensure_cache_fn,
                                                                       mol_strategy="bioisostere_filtered",
                                                                       mut_seed=seed + fold_idx),
            "Random-SMILES": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache,
                                                                precomputed_mol_mutants, ensure_cache_fn,
                                                                mol_strategy="smiles_random",
                                                                mut_seed=seed + fold_idx)
        }
        for name, d_tr in dsets.items():
            auc = train_eval_lgbm(d_tr, test_df, "Molecule-Disjoint", caches)
            mol_rows.append({"Fold": f"Fold {fold_idx}", "Method": name, "ROC-AUC": auc})

    df_mol_out = pd.DataFrame(mol_rows).pivot(index="Fold", columns="Method", values="ROC-AUC")
    print(f"\nMolecule Fold Breakdown Table: Molecule-Disjoint")
    print(df_mol_out.to_string())
    df_mol_out.to_csv("results_exp2_mol_Molecule-Disjoint.csv")