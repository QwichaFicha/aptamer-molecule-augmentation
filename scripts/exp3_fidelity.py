import numpy as np
import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_mol, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 3: fidelity filtering benchmark (molecule-disjoint)")

    methods = ["Baseline", "Random", "GC-Preserving", "Paired-All", "Paired-Filtered"]
    res_dict = {k: {"ROC-AUC": [], "MCC": []} for k in methods}

    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 3: Fidelity")):
        train_df = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_df)
        ensure_cache_fn(test_df)

        dsets = {
            "Baseline": train_df,
            "Random": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                         ensure_cache_fn, seq_strategy="random",
                                                         mut_seed=seed + fold_idx),
            "GC-Preserving": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                precomputed_mol_mutants, ensure_cache_fn,
                                                                seq_strategy="gc_preserving", mut_seed=seed + fold_idx),
            "Paired-All": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                             ensure_cache_fn, seq_strategy="paired_all",
                                                             mut_seed=seed + fold_idx),
            "Paired-Filtered": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                  precomputed_mol_mutants, ensure_cache_fn,
                                                                  seq_strategy="paired_filtered",
                                                                  mut_seed=seed + fold_idx)
        }
        for name, d_tr in dsets.items():
            scores = train_eval_lgbm(d_tr, test_df, "Molecule-Disjoint", caches, return_all_metrics=True)
            res_dict[name]["ROC-AUC"].append(scores["ROC-AUC"])
            res_dict[name]["MCC"].append(scores["MCC"])

    summary = [{"Configuration": name,
                "ROC-AUC": f"{np.mean(res_dict[name]['ROC-AUC']):.4f} ± {np.std(res_dict[name]['ROC-AUC']):.4f}",
                "MCC": f"{np.mean(res_dict[name]['MCC']):.4f} ± {np.std(res_dict[name]['MCC']):.4f}"} for name in
               methods]
    df_out = pd.DataFrame(summary).set_index("Configuration")
    print("\nFidelity Filtering Table:")
    print(df_out.to_string())
    df_out.to_csv("results_exp3_fidelity.csv")