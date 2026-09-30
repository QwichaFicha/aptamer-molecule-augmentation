import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np


def find_file(filename):
    for root, _, files in os.walk('.'):
        if filename in files:
            return os.path.join(root, filename)
    for root, _, files in os.walk('/kaggle/input'):
        if filename in files:
            return os.path.join(root, filename)
    return filename


def load_splits(file_name):
    path = find_file(file_name)
    with open(path, "r") as f:
        data = json.load(f)
    return [(np.array(d["train_idx"]), np.array(d["val_idx"])) for d in data]


def _load_apta_context(seed: int = 42):
    import pandas as pd
    import torch
    import RNA
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, Crippen

    from src.augmenters import COMPILED_BIOISO, COMPILED_BREAKING, random_smiles_perturb
    from src.encoders import (
        chemberta_embed_batch,
        clamp_embed_batch,
        get_morgan_fp,
        kmer_freq_with_type_bit,
        morgan_gen,
        onehot_with_type_bit,
        unimol_embed_batch,
    )

    RDLogger.DisableLog("rdApp.*")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing Benchmark on Device: {device}")

    df_dataset = pd.read_csv(find_file("AptaBench_dataset.csv")).reset_index(drop=True)
    splits_dict = {
        "Stratified": load_splits("stratified.json"),
        "Aptamer-Disjoint": load_splits("disjoint_aptamer.json"),
        "Molecule-Disjoint": load_splits("disjoint_molecule.json"),
    }

    cache_file = "precomputed_caches.pkl"
    if os.path.exists(cache_file):
        print("Loading precomputed feature caches from disk...")
        with open(cache_file, "rb") as f:
            saved_data = pickle.load(f)
            struct_cache = saved_data["STRUCT_CACHE"]
            precomputed_mol_mutants = saved_data["PRECOMPUTED_MOL_MUTANTS"]
            kmer4_cache = saved_data["KMER4_CACHE"]
            onehot_flat_cache = saved_data["ONEHOT_FLAT_CACHE"]
            morgan_cache = saved_data["MORGAN_CACHE"]
            chemberta_cache = saved_data["CHEMBERTA_CACHE"]
            unimol_cache = saved_data["UNIMOL_CACHE"]
            clamp_cache = saved_data["CLAMP_CACHE"]
        print("Caches loaded successfully.")
    else:
        print("Precomputing representations and mutant pools...")
        struct_cache = {seq: RNA.fold(seq.strip().upper().replace("T", "U")) for seq in df_dataset["sequence"].unique()}
        unique_smiles = df_dataset["canonical_smiles"].unique().tolist()

        precomputed_mol_mutants = {
            "bioisostere_all": {},
            "bioisostere_filtered": {},
            "breaking": {},
            "smiles_random": {},
        }

        for smi in unique_smiles:
            mol = Chem.MolFromSmiles(smi)
            if not mol:
                for k in precomputed_mol_mutants:
                    precomputed_mol_mutants[k][smi] = []
                continue
            orig_fp = morgan_gen.GetFingerprint(mol)
            orig_mw = Descriptors.MolWt(mol)
            orig_logp = Crippen.MolLogP(mol)

            all_bio = set()
            for rxn in COMPILED_BIOISO:
                try:
                    ps = rxn.RunReactants((mol,))
                    for p_tup in ps:
                        p = p_tup[0]
                        Chem.SanitizeMol(p)
                        p_smi = Chem.MolToSmiles(p)
                        if p_smi and p_smi != smi:
                            all_bio.add(p_smi)
                except Exception:
                    pass
            precomputed_mol_mutants["bioisostere_all"][smi] = list(all_bio)

            filtered = []
            for cand in all_bio:
                c_mol = Chem.MolFromSmiles(cand)
                if c_mol:
                    c_fp = morgan_gen.GetFingerprint(c_mol)
                    if (
                        DataStructs.TanimotoSimilarity(orig_fp, c_fp) >= 0.60
                        and abs(orig_mw - Descriptors.MolWt(c_mol)) <= 50.0
                        and abs(orig_logp - Crippen.MolLogP(c_mol)) <= 0.80
                    ):
                        filtered.append(cand)
            precomputed_mol_mutants["bioisostere_filtered"][smi] = filtered

            all_breaking = set()
            for rxn in COMPILED_BREAKING:
                try:
                    ps = rxn.RunReactants((mol,))
                    for p_tup in ps:
                        p = p_tup[0]
                        Chem.SanitizeMol(p)
                        p_smi = Chem.MolToSmiles(p)
                        if p_smi and p_smi != smi:
                            all_breaking.add(p_smi)
                except Exception:
                    pass
            precomputed_mol_mutants["breaking"][smi] = list(all_breaking)

            rand_smi_set = set()
            for _ in range(10):
                r_smi = random_smiles_perturb(smi)
                if r_smi and r_smi != smi:
                    rand_smi_set.add(r_smi)
            precomputed_mol_mutants["smiles_random"][smi] = list(rand_smi_set)

        unique_seqs = df_dataset["sequence"].unique().tolist()
        kmer4_cache = {s: emb for s, emb in zip(unique_seqs, kmer_freq_with_type_bit(unique_seqs))}
        onehot_flat_cache = {s: emb for s, emb in zip(unique_seqs, onehot_with_type_bit(unique_seqs))}
        morgan_cache = {s: get_morgan_fp(s) for s in unique_smiles}

        all_mut_smiles = set(unique_smiles)
        for group in precomputed_mol_mutants.values():
            for mutants in group.values():
                all_mut_smiles.update(mutants)
        all_mut_smiles = list(all_mut_smiles)

        for s in all_mut_smiles:
            if s not in morgan_cache:
                morgan_cache[s] = get_morgan_fp(s)

        chemberta_cache = {s: emb for s, emb in zip(all_mut_smiles, chemberta_embed_batch(all_mut_smiles, device))}
        unimol_cache = {s: emb for s, emb in zip(all_mut_smiles, unimol_embed_batch(all_mut_smiles, device))}
        clamp_cache = {s: emb for s, emb in zip(all_mut_smiles, clamp_embed_batch(all_mut_smiles, device))}

        with open(cache_file, "wb") as f:
            pickle.dump(
                {
                    "STRUCT_CACHE": struct_cache,
                    "PRECOMPUTED_MOL_MUTANTS": precomputed_mol_mutants,
                    "KMER4_CACHE": kmer4_cache,
                    "ONEHOT_FLAT_CACHE": onehot_flat_cache,
                    "MORGAN_CACHE": morgan_cache,
                    "CHEMBERTA_CACHE": chemberta_cache,
                    "UNIMOL_CACHE": unimol_cache,
                    "CLAMP_CACHE": clamp_cache,
                },
                f,
            )

    caches = {
        "KMER4": kmer4_cache,
        "ONEHOT_FLAT": onehot_flat_cache,
        "MORGAN": morgan_cache,
        "CHEMBERTA": chemberta_cache,
        "UNIMOL": unimol_cache,
        "CLAMP": clamp_cache,
    }

    def ensure_cache_integrity(df_sub):
        missing_seqs = [s for s in df_sub["sequence"] if s not in caches["KMER4"] or s not in caches["ONEHOT_FLAT"]]
        if missing_seqs:
            missing_seqs_local = list(set(missing_seqs))
            k_embs = kmer_freq_with_type_bit(missing_seqs_local)
            o_embs = onehot_with_type_bit(missing_seqs_local)
            for s, k_e, o_e in zip(missing_seqs_local, k_embs, o_embs):
                caches["KMER4"][s] = k_e
                caches["ONEHOT_FLAT"][s] = o_e

        missing_smiles = [
            s
            for s in df_sub["canonical_smiles"]
            if s not in caches["MORGAN"] or s not in caches["CHEMBERTA"] or s not in caches["UNIMOL"] or s not in caches["CLAMP"]
        ]
        if missing_smiles:
            missing_smiles_local = list(set(missing_smiles))
            for s in missing_smiles_local:
                if s not in caches["MORGAN"]:
                    caches["MORGAN"][s] = get_morgan_fp(s)
            ch_missing = [s for s in missing_smiles_local if s not in caches["CHEMBERTA"]]
            if ch_missing:
                ch_embs = chemberta_embed_batch(ch_missing, device)
                for s, emb in zip(ch_missing, ch_embs):
                    caches["CHEMBERTA"][s] = emb
            uni_missing = [s for s in missing_smiles_local if s not in caches["UNIMOL"]]
            if uni_missing:
                uni_embs = unimol_embed_batch(uni_missing, device)
                for s, emb in zip(uni_missing, uni_embs):
                    caches["UNIMOL"][s] = emb
            clamp_missing = [s for s in missing_smiles_local if s not in caches["CLAMP"]]
            if clamp_missing:
                clamp_embs = clamp_embed_batch(clamp_missing, device)
                for s, emb in zip(clamp_missing, clamp_embs):
                    caches["CLAMP"][s] = emb

    return df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, device


def _run_experiments_1_to_7(exp: str, seed: int):
    from scripts import (
        exp1_low_data,
        exp2_fold_stability,
        exp3_fidelity,
        exp4_ablation,
        exp5_dual_ratio,
        exp6_model_pool,
        exp7_shift_aware,
    )

    df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, device = _load_apta_context(seed)

    if exp in ["1", "all"]:
        exp1_low_data.run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, seed)
    if exp in ["2", "all"]:
        exp2_fold_stability.run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, seed)
    if exp in ["3", "all"]:
        exp3_fidelity.run(
            df_dataset,
            splits_dict["Molecule-Disjoint"],
            caches,
            struct_cache,
            precomputed_mol_mutants,
            ensure_cache_integrity,
            seed,
        )
    if exp in ["4", "all"]:
        exp4_ablation.run(
            df_dataset,
            splits_dict["Molecule-Disjoint"],
            caches,
            struct_cache,
            precomputed_mol_mutants,
            ensure_cache_integrity,
            seed,
        )
    if exp in ["5", "all"]:
        exp5_dual_ratio.run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, seed)
    if exp in ["6", "all"]:
        exp6_model_pool.run(
            df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, device, seed
        )
    if exp == "7":
        exp7_shift_aware.run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_integrity, seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Aptamer-Molecule Augmentation Benchmark Runner")
    parser.add_argument(
        "--exp",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "all"],
        help="Experiment number to run (1-9). 'all' preserves the legacy Exp1-6 suite.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for experiment execution.")
    parser.add_argument(
        "--davis-dataset",
        type=str,
        default="davis_dataset.csv",
        help="Path to Davis DTI CSV for Experiment 8.",
    )
    parser.add_argument(
        "--sequence-protein-dataset",
        type=str,
        default=None,
        help="Path to sequence-protein CSV for Experiment 9.",
    )
    parser.add_argument(
        "--exp9-protocol",
        type=str,
        default="Stratified",
        choices=["Stratified", "Sequence-Disjoint", "Protein-Disjoint"],
        help="Evaluation protocol for Experiment 9.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.exp in {"1", "2", "3", "4", "5", "6", "7", "all"}:
        _run_experiments_1_to_7(args.exp, args.seed)
        return

    if args.exp == "8":
        import pandas as pd
        from scripts import exp8_dti_generalization

        dataset_path = Path(args.davis_dataset)
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Davis dataset not found: {dataset_path}. Provide --davis-dataset PATH to a CSV with "
                "columns [protein_sequence|target_sequence, canonical_smiles, label]."
            )
        exp8_dti_generalization.run(pd.read_csv(dataset_path), seed=args.seed)
        return

    if args.exp == "9":
        if not args.sequence_protein_dataset:
            parser.error(
                "Experiment 9 requires --sequence-protein-dataset PATH. Example: "
                "--sequence-protein-dataset path/to/rna_or_peptide_protein.csv"
            )

        from scripts.exp9_sequence_protein_extension import SequenceProteinConfig, run

        cfg = SequenceProteinConfig(
            dataset_path=args.sequence_protein_dataset,
            protocol=args.exp9_protocol,
            seed=args.seed,
        )
        run(cfg)
        return

    parser.error(f"Unsupported experiment: {args.exp}")


if __name__ == "__main__":
    main()