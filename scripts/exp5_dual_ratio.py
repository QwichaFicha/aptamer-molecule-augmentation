import numpy as np
import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 5: dual-aug, class selectivity")

    # 5.1 DualAug Synergy across 3 splits
    exp1_modes = ["Baseline", "Best SeqAug x1", "Best MolAug x1", "DualAug x1"]
    exp1_res = []
    for split_name, splits in splits_dict.items():
        res_modes = {m: [] for m in exp1_modes}
        for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits, desc=f"Exp 5.1: DualAug ({split_name})")):
            train_df = df_dataset.iloc[tr_idx].copy()
            test_df = df_dataset.iloc[va_idx].copy()
            ensure_cache_fn(train_df)
            ensure_cache_fn(test_df)

            dsets = {
                "Baseline": train_df,
                "Best SeqAug x1": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                     precomputed_mol_mutants, ensure_cache_fn,
                                                                     mut_seed=seed + fold_idx),
                "Best MolAug x1": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache,
                                                                     precomputed_mol_mutants, ensure_cache_fn,
                                                                     mut_seed=seed + fold_idx),
                "DualAug x1": generate_exact_budget_augmentation(train_df, "dual", 1, struct_cache,
                                                                 precomputed_mol_mutants, ensure_cache_fn,
                                                                 mut_seed=seed + fold_idx)
            }
            for m_name, d_tr in dsets.items():
                auc = train_eval_lgbm(d_tr, test_df, split_name, caches)
                res_modes[m_name].append(auc)

        for m_name in exp1_modes:
            exp1_res.append({"Split": split_name, "Configuration": m_name,
                             "ROC-AUC": f"{np.mean(res_modes[m_name]):.4f} ± {np.std(res_modes[m_name]):.4f}"})
    df_dual = pd.DataFrame(exp1_res).pivot(index="Configuration", columns="Split", values="ROC-AUC")
    print("\n5.1 DualAug Synergy Table:")
    print(df_dual.to_string())
    df_dual.to_csv("results_exp5_dual_synergy.csv")

    # 5.2 Class Selectivity
    class_rows = []
    for split_name, mode in [("Aptamer-Disjoint", "seq"), ("Molecule-Disjoint", "mol")]:
        splits = splits_dict[split_name]
        for c_label, c_filter in [("Baseline", "none"), ("Positive-only", "positive_only"),
                                  ("Negative-only", "negative_only"), ("Both classes", "both")]:
            aucs = []
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                train_df = df_dataset.iloc[tr_idx].copy()
                test_df = df_dataset.iloc[va_idx].copy()
                ensure_cache_fn(train_df)
                ensure_cache_fn(test_df)

                d_tr = train_df if c_filter == "none" else generate_exact_budget_augmentation(train_df, mode, 1,
                                                                                              struct_cache,
                                                                                              precomputed_mol_mutants,
                                                                                              ensure_cache_fn,
                                                                                              class_filter=c_filter,
                                                                                              mut_seed=seed + fold_idx)
                auc = train_eval_lgbm(d_tr, test_df, split_name, caches)
                aucs.append(auc)
            class_rows.append({"Protocol": split_name, "Class Setting": c_label,
                               "ROC-AUC": f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}"})
    df_class = pd.DataFrame(class_rows).pivot(index="Class Setting", columns="Protocol", values="ROC-AUC")
    print("\n5.2 Class Selectivity Table:")
    print(df_class.to_string())
    df_class.to_csv("results_exp5_class_selectivity.csv")

    # 5.3 Representative Augmentation-Ratio Screening
    table6_configs = [
        ("Paired", "Molecule-Disjoint", "seq", "paired_filtered", "bioisostere_filtered"),
        ("Bioisostere", "Molecule-Disjoint", "mol", "paired_filtered", "bioisostere_filtered"),
        ("DualAug", "Aptamer-Disjoint", "dual", "paired_filtered", "bioisostere_filtered"),
        ("DualAug", "Molecule-Disjoint", "dual", "paired_filtered", "bioisostere_filtered"),
    ]
    ratios = [1, 2, 4]
    table6_rows = []

    for aug_name, split_name, mode, seq_strat, mol_strat in tqdm(table6_configs, desc="Exp 5.3: Table 6 Ratio"):
        splits = splits_dict[split_name]
        row_dict = {"Augmentation": aug_name, "Protocol": split_name}
        for r in ratios:
            aucs = []
            for fold_idx, (tr_idx, va_idx) in enumerate(splits):
                train_df = df_dataset.iloc[tr_idx].copy()
                test_df = df_dataset.iloc[va_idx].copy()
                ensure_cache_fn(train_df)
                ensure_cache_fn(test_df)

                aug_tr = generate_exact_budget_augmentation(train_df, mode=mode, num_aug=r, struct_cache=struct_cache,
                                                            precomputed_mol_mutants=precomputed_mol_mutants,
                                                            ensure_cache_fn=ensure_cache_fn, seq_strategy=seq_strat,
                                                            mol_strategy=mol_strat, mut_seed=seed + fold_idx)
                auc = train_eval_lgbm(aug_tr, test_df, split_name, caches)
                aucs.append(auc)
            row_dict[f"x{r}"] = f"{np.mean(aucs):.4f} ± {np.std(aucs):.4f}"
        table6_rows.append(row_dict)

    df_table6 = pd.DataFrame(table6_rows).set_index(["Augmentation", "Protocol"])
    print("\n5.3 Representative Augmentation-Ratio Screening:")
    print(df_table6.to_string())
    df_table6.to_csv("results_table6_ratio_screening.csv")