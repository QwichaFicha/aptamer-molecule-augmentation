import numpy as np
import pandas as pd
from tqdm import tqdm
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen
import RNA
from src.encoders import morgan_gen
from src.augmenters import (
    random_mutate_exact_4nt, gc_preserving_random_mutate, mutate_exact_2_pairs,
    structure_breaking_mutate, random_smiles_perturb, generate_exact_budget_augmentation
)
from src.trainers import train_eval_lgbm


def run(df_dataset, splits_mol, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, seed=42):
    print("Experiment 3: BIOLOGICAL & CHEMICAL FIDELITY BENCHMARK")

    # 3.1 Sequence-side Structural Fidelity & Downstream ML
    print("\n3.1 Sequence-side Structural Fidelity")
    active_aptamers = df_dataset[df_dataset['label'] == 1].head(400)
    seq_fidelity_records = []
    for _, row in active_aptamers.iterrows():
        s_orig, t_orig = row['sequence'], row['type']
        clean = s_orig.strip().upper().replace("T", "U")
        st_orig, mfe_orig = struct_cache.get(clean, RNA.fold(clean))

        variants = {
            "Paired-4nt": mutate_exact_2_pairs(s_orig, st_orig, t_orig),
            "Random-4nt": random_mutate_exact_4nt(s_orig, t_orig),
            "GC-Preserving-4nt": gc_preserving_random_mutate(s_orig, t_orig),
            "Structure-Breaking-4nt": structure_breaking_mutate(s_orig, st_orig, t_orig)
        }

        for name, s_m in variants.items():
            st_m, mfe_m = RNA.fold(s_m.strip().upper().replace("T", "U"))
            seq_fidelity_records.append({
                "Strategy": name,
                "Struct. sim.": 1.0 - sum(c1 != c2 for c1, c2 in zip(st_orig, st_m)) / max(1, len(st_orig)),
                "BP dist.": RNA.bp_distance(st_orig, st_m),
                "|Delta MFE|": abs(mfe_orig - mfe_m)
            })
    df_seq_fid_means = pd.DataFrame(seq_fidelity_records).groupby("Strategy").mean()

    seq_methods = ["Baseline", "Paired-4nt", "Paired-Filtered", "Random-4nt", "GC-Preserving-4nt", "Structure-Breaking-4nt"]
    seq_ml_res = {k: {"ROC-AUC": [], "MCC": []} for k in seq_methods}

    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 3.1: Downstream ML")):
        train_df = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_df)
        ensure_cache_fn(test_df)

        dsets = {
            "Baseline": train_df,
            "Paired-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                             ensure_cache_fn, seq_strategy="paired_all",
                                                             mut_seed=seed + fold_idx),
            "Paired-Filtered": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                                  ensure_cache_fn, seq_strategy="paired_filtered",
                                                                  mut_seed=seed + fold_idx),
            "Random-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                             ensure_cache_fn, seq_strategy="random",
                                                             mut_seed=seed + fold_idx),
            "GC-Preserving-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                                    ensure_cache_fn, seq_strategy="gc_preserving",
                                                                    mut_seed=seed + fold_idx),
            "Structure-Breaking-4nt": generate_exact_budget_augmentation(train_df, "seq", 1, struct_cache, precomputed_mol_mutants,
                                                                         ensure_cache_fn, seq_strategy="structure_breaking",
                                                                         mut_seed=seed + fold_idx)
        }
        for name, d_tr in dsets.items():
            scores = train_eval_lgbm(d_tr, test_df, "Molecule-Disjoint", caches, return_all_metrics=True)
            seq_ml_res[name]["ROC-AUC"].append(scores["ROC-AUC"])
            seq_ml_res[name]["MCC"].append(scores["MCC"])

    t1_rows = []
    for name in seq_methods:
        fid_data = df_seq_fid_means.loc[name].to_dict() if name in df_seq_fid_means.index else {}
        t1_rows.append({
            "Strategy": name,
            "Struct. sim.": f"{fid_data.get('Struct. sim.', float('nan')):.4f}" if "Struct. sim." in fid_data else "–",
            "BP dist.": f"{fid_data.get('BP dist.', float('nan')):.4f}" if "BP dist." in fid_data else "–",
            "|Delta MFE|": f"{fid_data.get('|Delta MFE|', float('nan')):.4f}" if "|Delta MFE|" in fid_data else "–",
            "ROC-AUC": f"{np.mean(seq_ml_res[name]['ROC-AUC']):.4f} ± {np.std(seq_ml_res[name]['ROC-AUC']):.4f}",
            "MCC": f"{np.mean(seq_ml_res[name]['MCC']):.4f} ± {np.std(seq_ml_res[name]['MCC']):.4f}"
        })
    df_table1 = pd.DataFrame(t1_rows).set_index("Strategy")
    print("\nSequence-side augmentation: structural fidelity and downstream performance:")
    print(df_table1.to_string())
    df_table1.to_csv("results_table1_seq_fidelity.csv")

    # 3.2 Molecule-side Chemical Fidelity & Downstream ML
    print("\n3.2 Molecule-side Chemical Fidelity")
    active_mols = df_dataset[df_dataset['label'] == 1]['canonical_smiles'].drop_duplicates().head(400)
    mol_fidelity_records = []

    for smi in active_mols:
        mol = Chem.MolFromSmiles(smi)
        if not mol:
            continue
        orig_fp = morgan_gen.GetFingerprint(mol)
        orig_mw = Descriptors.MolWt(mol)
        orig_logp = Crippen.MolLogP(mol)

        # Candidates
        smi_rand = random_smiles_perturb(smi)
        bio_cands = precomputed_mol_mutants.get("bioisostere_all", {}).get(smi, [])
        break_cands = precomputed_mol_mutants.get("breaking", {}).get(smi, [])

        eval_candidates = {
            "Random-SMILES": [smi_rand] if smi_rand else [],
            "Bioisostere-All": bio_cands,
            "Chemistry-Breaking": break_cands
        }

        for strat_name, cand_list in eval_candidates.items():
            for c_smi in cand_list[:1]:  # evaluate primary representative analogue
                c_mol = Chem.MolFromSmiles(c_smi)
                if not c_mol:
                    continue
                c_fp = morgan_gen.GetFingerprint(c_mol)
                mol_fidelity_records.append({
                    "Strategy": strat_name,
                    "Tanimoto": DataStructs.TanimotoSimilarity(orig_fp, c_fp),
                    "Delta MW [Da]": abs(orig_mw - Descriptors.MolWt(c_mol)),
                    "Delta LogP": abs(orig_logp - Crippen.MolLogP(c_mol))
                })

    df_mol_fid_means = pd.DataFrame(mol_fidelity_records).groupby("Strategy").mean()

    # Downstream ML
    mol_methods = ["Baseline", "Random-SMILES", "Bioisostere-All", "Bioisostere-Filtered", "Chemistry-Breaking"]
    mol_ml_res = {k: {"ROC-AUC": [], "MCC": []} for k in mol_methods}

    for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits_mol, desc="Exp 3.2: Table 2 Downstream ML")):
        train_df = df_dataset.iloc[tr_idx].copy()
        test_df = df_dataset.iloc[va_idx].copy()
        ensure_cache_fn(train_df)
        ensure_cache_fn(test_df)

        dsets = {
            "Baseline": train_df,
            "Random-SMILES": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache, precomputed_mol_mutants,
                                                                ensure_cache_fn, mol_strategy="smiles_random",
                                                                mut_seed=seed + fold_idx),
            "Bioisostere-All": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache, precomputed_mol_mutants,
                                                                  ensure_cache_fn, mol_strategy="bioisostere_all",
                                                                  mut_seed=seed + fold_idx),
            "Bioisostere-Filtered": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache, precomputed_mol_mutants,
                                                                       ensure_cache_fn, mol_strategy="bioisostere_filtered",
                                                                       mut_seed=seed + fold_idx),
            "Chemistry-Breaking": generate_exact_budget_augmentation(train_df, "mol", 1, struct_cache, precomputed_mol_mutants,
                                                                     ensure_cache_fn, mol_strategy="breaking",
                                                                     mut_seed=seed + fold_idx)
        }
        for name, d_tr in dsets.items():
            scores = train_eval_lgbm(d_tr, test_df, "Molecule-Disjoint", caches, return_all_metrics=True)
            mol_ml_res[name]["ROC-AUC"].append(scores["ROC-AUC"])
            mol_ml_res[name]["MCC"].append(scores["MCC"])

    t2_rows = []
    for name in mol_methods:
        fid_data = df_mol_fid_means.loc[name].to_dict() if name in df_mol_fid_means.index else {}
        t2_rows.append({
            "Strategy": name,
            "Tanimoto": f"{fid_data.get('Tanimoto', float('nan')):.4f}" if "Tanimoto" in fid_data else "–",
            "Delta MW [Da]": f"{fid_data.get('Delta MW [Da]', float('nan')):.2f}" if "Delta MW [Da]" in fid_data else "–",
            "Delta LogP": f"{fid_data.get('Delta LogP', float('nan')):.3f}" if "Delta LogP" in fid_data else "–",
            "ROC-AUC": f"{np.mean(mol_ml_res[name]['ROC-AUC']):.4f} ± {np.std(mol_ml_res[name]['ROC-AUC']):.4f}",
            "MCC": f"{np.mean(mol_ml_res[name]['MCC']):.4f} ± {np.std(mol_ml_res[name]['MCC']):.4f}"
        })
    df_table2 = pd.DataFrame(t2_rows).set_index("Strategy")
    print("\nMolecule-side augmentation: chemical fidelity and downstream performance")
    print(df_table2.to_string())
    df_table2.to_csv("results_table2_mol_fidelity.csv")