import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen
import RNA
from src.augmenters import (
    random_mutate_exact_4nt, gc_preserving_random_mutate, mutate_exact_2_pairs,
    structure_breaking_mutate, AllChem, generate_exact_budget_augmentation
)
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_mol, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 4: STRUCTURE-BREAKING & ABLATION STUDY")

    # 4.1 Biophysical RNA Profile
    active_samples = df_dataset[df_dataset['label'] == 1].head(400)
    bio_records = []
    for _, row in active_samples.iterrows():
        s_orig, t_orig = row['sequence'], row['type']
        clean = s_orig.strip().upper().replace("T", "U")
        st_orig, mfe_orig = struct_cache.get(clean, RNA.fold(clean))

        s_rand = random_mutate_exact_4nt(s_orig, t_orig)
        s_gc = gc_preserving_random_mutate(s_orig, t_orig)
        s_pair = mutate_exact_2_pairs(s_orig, st_orig, t_orig)
        s_break = structure_breaking_mutate(s_orig, st_orig, t_orig)

        for name, s_m in [("Random-4nt", s_rand), ("GC-Preserving-4nt", s_gc), ("Paired-4nt", s_pair),
                          ("Structure-Breaking-4nt", s_break)]:
            st_m, mfe_m = RNA.fold(s_m.strip().upper().replace("T", "U"))
            bio_records.append({
                "Strategy": name,
                "Structure Similarity": 1.0 - sum(c1 != c2 for c1, c2 in zip(st_orig, st_m)) / len(st_orig),
                "BP Distance": RNA.bp_distance(st_orig, st_m),
                "Delta MFE": abs(mfe_orig - mfe_m)
            })
    df_bio = pd.DataFrame(bio_records).groupby("Strategy").mean()
    print("\nBiophysical Profile Table:")
    print(df_bio.to_string())
    df_bio.to_csv("results_exp4_biophysics.csv")

    # 4.2 Downstream ML Test
    methods = ["Baseline", "Random-4nt", "GC-Preserving-4nt", "Paired-4nt", "Structure-Breaking-4nt"]
    ml_res = {k: {"ROC-AUC": [], "PR-AUC": [], "MCC": [], "F1": []} for k in methods}

    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 4: Downstream ML")):
        train_df = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_df)
        ensure_cache_fn(test_df)

        dsets = {
            "Baseline": train_df,
            "Random-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                             ensure_cache_fn, seq_strategy="random",
                                                             mut_seed=seed + fold_idx),
            "GC-Preserving-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                    precomputed_mol_mutants, ensure_cache_fn,
                                                                    seq_strategy="gc_preserving",
                                                                    mut_seed=seed + fold_idx),
            "Paired-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                             ensure_cache_fn, seq_strategy="paired_filtered",
                                                             mut_seed=seed + fold_idx),
            "Structure-Breaking-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache,
                                                                         precomputed_mol_mutants, ensure_cache_fn,
                                                                         seq_strategy="structure_breaking",
                                                                         mut_seed=seed + fold_idx)
        }
        for name, d_tr in dsets.items():
            scores = train_eval_lgbm(d_tr, test_df, "Molecule-Disjoint", caches, return_all_metrics=True)
            for m in ["ROC-AUC", "PR-AUC", "MCC", "F1"]: ml_res[name][m].append(scores[m])

    summary_ml = [{"Strategy": k, **{m: f"{np.mean(ml_res[k][m]):.4f} ± {np.std(ml_res[k][m]):.4f}" for m in
                                     ["ROC-AUC", "PR-AUC", "MCC", "F1"]}} for k in methods]
    df_ml = pd.DataFrame(summary_ml).set_index("Strategy")
    print("\nDownstream ML Ablation Table:")
    print(df_ml.to_string())
    df_ml.to_csv("results_exp4_downstream_ml.csv")