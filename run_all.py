import os
import json
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
import RNA
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Crippen

from src.encoders import (
    kmer_freq_with_type_bit, onehot_with_type_bit, get_morgan_fp,
    chemberta_embed_batch, unimol_embed_batch, clamp_embed_batch, morgan_gen
)
from src.augmenters import COMPILED_BIOISO, COMPILED_BREAKING, random_smiles_perturb

from scripts import (
    exp1_low_data,
    exp2_fold_stability,
    exp3_fidelity,
    exp4_ablation,
    exp5_dual_ratio,
    exp6_model_pool,
    exp7_shift_aware,
)

RDLogger.DisableLog('rdApp.*')

SEED = 42
torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing Benchmark on Device: {DEVICE}")


def find_file(filename):
    for root, _, files in os.walk('.'):
        if filename in files:
            return os.path.join(root, filename)
    for root, _, files in os.walk('/kaggle/input'):
        if filename in files:
            return os.path.join(root, filename)
    return filename


df_dataset = pd.read_csv(find_file("AptaBench_dataset.csv")).reset_index(drop=True)


def load_splits(file_name):
    path = find_file(file_name)
    with open(path, "r") as f:
        data = json.load(f)
    return [(np.array(d["train_idx"]), np.array(d["val_idx"])) for d in data]


splits_dict = {
    "Stratified": load_splits("stratified.json"),
    "Aptamer-Disjoint": load_splits("disjoint_aptamer.json"),
    "Molecule-Disjoint": load_splits("disjoint_molecule.json")
}

CACHE_FILE = "precomputed_caches.pkl"

if os.path.exists(CACHE_FILE):
    print("Loading precomputed feature caches from disk...")
    with open(CACHE_FILE, "rb") as f:
        saved_data = pickle.load(f)
        STRUCT_CACHE = saved_data["STRUCT_CACHE"]
        PRECOMPUTED_MOL_MUTANTS = saved_data["PRECOMPUTED_MOL_MUTANTS"]
        KMER4_CACHE = saved_data["KMER4_CACHE"]
        ONEHOT_FLAT_CACHE = saved_data["ONEHOT_FLAT_CACHE"]
        MORGAN_CACHE = saved_data["MORGAN_CACHE"]
        CHEMBERTA_CACHE = saved_data["CHEMBERTA_CACHE"]
        UNIMOL_CACHE = saved_data["UNIMOL_CACHE"]
        CLAMP_CACHE = saved_data["CLAMP_CACHE"]
    print("Caches loaded successfully.")
else:
    print("Precomputing representations and mutant pools...")
    STRUCT_CACHE = {seq: RNA.fold(seq.strip().upper().replace("T", "U")) for seq in df_dataset['sequence'].unique()}
    unique_smiles = df_dataset['canonical_smiles'].unique().tolist()

    PRECOMPUTED_MOL_MUTANTS = {
        "bioisostere_all": {},
        "bioisostere_filtered": {},
        "breaking": {},
        "smiles_random": {}
    }

    for smi in unique_smiles:
        mol = Chem.MolFromSmiles(smi)
        if not mol:
            for k in PRECOMPUTED_MOL_MUTANTS:
                PRECOMPUTED_MOL_MUTANTS[k][smi] = []
            continue
        orig_fp = morgan_gen.GetFingerprint(mol)
        orig_mw = Descriptors.MolWt(mol)
        orig_logp = Crippen.MolLogP(mol)

        # 1. Bioisosteric Reactions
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
        PRECOMPUTED_MOL_MUTANTS["bioisostere_all"][smi] = list(all_bio)

        filtered = []
        for cand in all_bio:
            c_mol = Chem.MolFromSmiles(cand)
            if c_mol:
                c_fp = morgan_gen.GetFingerprint(c_mol)
                if (DataStructs.TanimotoSimilarity(orig_fp, c_fp) >= 0.60 and
                        abs(orig_mw - Descriptors.MolWt(c_mol)) <= 50.0 and
                        abs(orig_logp - Crippen.MolLogP(c_mol)) <= 0.80):
                    filtered.append(cand)
        PRECOMPUTED_MOL_MUTANTS["bioisostere_filtered"][smi] = filtered

        # 2. Chemistry-Breaking Reactions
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
        PRECOMPUTED_MOL_MUTANTS["breaking"][smi] = list(all_breaking)

        # 3. Random SMILES
        rand_smi_set = set()
        for _ in range(10):
            r_smi = random_smiles_perturb(smi)
            if r_smi and r_smi != smi:
                rand_smi_set.add(r_smi)
        PRECOMPUTED_MOL_MUTANTS["smiles_random"][smi] = list(rand_smi_set)

    unique_seqs = df_dataset['sequence'].unique().tolist()
    KMER4_CACHE = {s: emb for s, emb in zip(unique_seqs, kmer_freq_with_type_bit(unique_seqs))}
    ONEHOT_FLAT_CACHE = {s: emb for s, emb in zip(unique_seqs, onehot_with_type_bit(unique_seqs))}
    MORGAN_CACHE = {s: get_morgan_fp(s) for s in unique_smiles}

    all_mut_smiles = set(unique_smiles)
    for group in PRECOMPUTED_MOL_MUTANTS.values():
        for mutants in group.values():
            all_mut_smiles.update(mutants)
    all_mut_smiles = list(all_mut_smiles)

    for s in all_mut_smiles:
        if s not in MORGAN_CACHE:
            MORGAN_CACHE[s] = get_morgan_fp(s)

    CHEMBERTA_CACHE = {s: emb for s, emb in zip(all_mut_smiles, chemberta_embed_batch(all_mut_smiles, DEVICE))}
    UNIMOL_CACHE = {s: emb for s, emb in zip(all_mut_smiles, unimol_embed_batch(all_mut_smiles, DEVICE))}
    CLAMP_CACHE = {s: emb for s, emb in zip(all_mut_smiles, clamp_embed_batch(all_mut_smiles, DEVICE))}

    with open(CACHE_FILE, "wb") as f:
        pickle.dump({
            "STRUCT_CACHE": STRUCT_CACHE, "PRECOMPUTED_MOL_MUTANTS": PRECOMPUTED_MOL_MUTANTS,
            "KMER4_CACHE": KMER4_CACHE, "ONEHOT_FLAT_CACHE": ONEHOT_FLAT_CACHE,
            "MORGAN_CACHE": MORGAN_CACHE, "CHEMBERTA_CACHE": CHEMBERTA_CACHE,
            "UNIMOL_CACHE": UNIMOL_CACHE, "CLAMP_CACHE": CLAMP_CACHE
        }, f)

CACHES = {
    "KMER4": KMER4_CACHE, "ONEHOT_FLAT": ONEHOT_FLAT_CACHE, "MORGAN": MORGAN_CACHE,
    "CHEMBERTA": CHEMBERTA_CACHE, "UNIMOL": UNIMOL_CACHE, "CLAMP": CLAMP_CACHE
}


def ensure_cache_integrity(df_sub):
    missing_seqs = [s for s in df_sub['sequence'] if s not in CACHES["KMER4"] or s not in CACHES["ONEHOT_FLAT"]]
    if missing_seqs:
        missing_seqs = list(set(missing_seqs))
        k_embs = kmer_freq_with_type_bit(missing_seqs)
        o_embs = onehot_with_type_bit(missing_seqs)
        for s, k_e, o_e in zip(missing_seqs, k_embs, o_embs):
            CACHES["KMER4"][s] = k_e
            CACHES["ONEHOT_FLAT"][s] = o_e

    missing_smiles = [s for s in df_sub['canonical_smiles'] if
                      s not in CACHES["MORGAN"] or s not in CACHES["CHEMBERTA"] or s not in CACHES["UNIMOL"] or s not in CACHES["CLAMP"]]
    if missing_smiles:
        missing_smiles = list(set(missing_smiles))
        for s in missing_smiles:
            if s not in CACHES["MORGAN"]:
                CACHES["MORGAN"][s] = get_morgan_fp(s)
        ch_missing = [s for s in missing_smiles if s not in CACHES["CHEMBERTA"]]
        if ch_missing:
            ch_embs = chemberta_embed_batch(ch_missing, DEVICE)
            for s, emb in zip(ch_missing, ch_embs):
                CACHES["CHEMBERTA"][s] = emb
        uni_missing = [s for s in missing_smiles if s not in CACHES["UNIMOL"]]
        if uni_missing:
            uni_embs = unimol_embed_batch(uni_missing, DEVICE)
            for s, emb in zip(uni_missing, uni_embs):
                CACHES["UNIMOL"][s] = emb
        clamp_missing = [s for s in missing_smiles if s not in CACHES["CLAMP"]]
        if clamp_missing:
            clamp_embs = clamp_embed_batch(clamp_missing, DEVICE)
            for s, emb in zip(clamp_missing, clamp_embs):
                CACHES["CLAMP"][s] = emb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aptamer-Molecule Augmentation Benchmark Runner")
    parser.add_argument("--exp", type=str, default="all", choices=["1", "2", "3", "4", "5", "6", "7", "all"],
                        help="Experiment number to run (1-7 or all; all preserves legacy 1-6 suite)")
    args = parser.parse_args()

    if args.exp in ["1", "all"]:
        exp1_low_data.run(df_dataset, splits_dict, CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                          ensure_cache_integrity, SEED)
    if args.exp in ["2", "all"]:
        exp2_fold_stability.run(df_dataset, splits_dict, CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                                ensure_cache_integrity, SEED)
    if args.exp in ["3", "all"]:
        exp3_fidelity.run(df_dataset, splits_dict["Molecule-Disjoint"], CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                          ensure_cache_integrity, SEED)
    if args.exp in ["4", "all"]:
        exp4_ablation.run(df_dataset, splits_dict["Molecule-Disjoint"], CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                          ensure_cache_integrity, SEED)
    if args.exp in ["5", "all"]:
        exp5_dual_ratio.run(df_dataset, splits_dict, CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                            ensure_cache_integrity, SEED)
    if args.exp in ["6", "all"]:
        exp6_model_pool.run(df_dataset, splits_dict, CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                            ensure_cache_integrity, DEVICE, SEED)
    if args.exp in ["7"]:
        exp7_shift_aware.run(df_dataset, splits_dict, CACHES, STRUCT_CACHE, PRECOMPUTED_MOL_MUTANTS,
                             ensure_cache_integrity, SEED)