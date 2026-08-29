import numpy as np
import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 5: dual-aug, class selectivity & ratio screening")

    # 5.1 DualAug across 3 splits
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

    # 5.2 Class Selectivity (Positive vs Negative-only)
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

    # 5.3 Ratio Screening (x1, x2, x4 on 10%, 25%, 100% Real Data)
    grid_fracs = [0.10, 0.25, 1.00]
    grid_ratios = [1, 2, 4]
    ratio_res = {(f, r): [] for f in grid_fracs for r in grid_ratios}

    splits_mol = splits_dict["Molecule-Disjoint"]
    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 5.3: Ratio Screening")):
        train_full = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_full)
        ensure_cache_fn(test_df)

        for frac in grid_fracs:
            train_sub = train_full.copy() if frac == 1.00 else train_full.sample(n=max(20, int(len(train_full) * frac)),
                                                                                 random_state=seed + fold_idx).copy()
            for r in grid_ratios:
                aug_tr = generate_exact_budget_augmentation(train_sub, "mol", r, struct_cache, precomputed_mol_mutants,
                                                            ensure_cache_fn, mol_strategy="bioisostere_filtered",
                                                            mut_seed=seed + fold_idx)
                auc = train_eval_lgbm(aug_tr, test_df, "Molecule-Disjoint", caches)
                ratio_res[(frac, r)].append(auc)

    ratio_summary = []
    for frac in grid_fracs:
        row = {"Real Data %": f"{int(frac * 100)}%"}
        for r in grid_ratios: row[
            f"BioIso x{r}"] = f"{np.mean(ratio_res[(frac, r)]):.4f} ± {np.std(ratio_res[(frac, r)]):.4f}"
        ratio_summary.append(row)
    df_ratio = pd.DataFrame(ratio_summary).set_index("Real Data %")
    print("\n5.3 Ratio Screening Table (Molecule-Disjoint):")
    print(df_ratio.to_string())
    df_ratio.to_csv("results_exp5_ratio_screening.csv")