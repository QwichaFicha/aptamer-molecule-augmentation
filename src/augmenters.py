import random
from typing import List, Tuple
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Crippen
import RNA
from src.encoders import get_morgan_fp, morgan_gen

# Default module-level caches
STRUCT_CACHE = {}
PRECOMPUTED_MOL_MUTANTS = {
    "bioisostere_all": {},
    "bioisostere_filtered": {},
    "breaking": {},
    "smiles_random": {}
}

ALLOWED_PAIRS_RNA = [("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")]
ALLOWED_PAIRS_DNA = [("A", "T"), ("T", "A"), ("G", "C"), ("C", "G")]

BIOISOSTERIC_SMIRKS = [
    ("[C:1](=O)[O;H1,O-]", "[C:1]1=NN=NN1"),
    ("[C:1]1=NN=NN1", "[C:1](=O)O"),
    ("[C,c:1][O;H1]", "[C:1]N"),
    ("[C,c:1][N;H2]", "[C:1]O"),
    ("[c:1][O;H1]", "[c:1]F"),
    ("[c:1]F", "[c:1]O"),
    ("[c:1]Cl", "[c:1]F"),
    ("[c:1]F", "[c:1]Cl"),
    ("[c:1]Cl", "[c:1]Br"),
    ("[c:1]Br", "[c:1]Cl"),
    ("[c:1]Cl", "[c:1]C(F)(F)F"),
    ("[c:1]C(F)(F)F", "[c:1]Cl"),
    ("[c:1]Cl", "[c:1]C"),
    ("[c:1][CH3]", "[c:1]Cl"),
    ("[C:1](=O)[O:2][C:3]", "[C:1](=O)[NH][C:3]"),
    ("[C:1](=O)[N;H1:2][C:3]", "[C:1](=O)O[C:3]"),
    ("[C,c:1][O:2][C,c:3]", "[C:1]S[C:3]"),
    ("[C,c:1][S:2][C,c:3]", "[C:1]O[C:3]"),
    ("[C,c:1][O:2][C,c:3]", "[C:1][NH][C:3]"),
]
COMPILED_BIOISO = [AllChem.ReactionFromSmarts(f"{a}>>{b}") for a, b in BIOISOSTERIC_SMIRKS]

BREAKING_SMIRKS = [
    ("[C,c:1](=O)[OH,NH2]", "[C:1]C"),
    ("[C,c:1][OH,NH2]", "[C:1]"),
    ("[c:1][Cl,Br,F]", "[c:1]")
]
COMPILED_BREAKING = [AllChem.ReactionFromSmarts(f"{a}>>{b}") for a, b in BREAKING_SMIRKS]


def parse_dot_bracket(structure: str) -> List[Tuple[int, int]]:
    stack, base_pairs = [], []
    for idx, char in enumerate(structure):
        if char == '(':
            stack.append(idx)
        elif char == ')':
            if stack:
                base_pairs.append((stack.pop(), idx))
    return base_pairs


def random_mutate_exact_4nt(seq: str, seq_type: str = "RNA") -> str:
    bases = ["A", "C", "G", "U"] if str(seq_type).upper() == "RNA" else ["A", "C", "G", "T"]
    seq_list = list(seq.upper())
    for idx in random.sample(range(len(seq_list)), min(4, len(seq_list))):
        cand = [b for b in bases if b != seq_list[idx]]
        if cand:
            seq_list[idx] = random.choice(cand)
    return "".join(seq_list)


def gc_preserving_random_mutate(seq: str, seq_type: str = "RNA") -> str:
    is_rna = (str(seq_type).upper() == "RNA")
    swap_map = {'G': 'C', 'C': 'G', 'A': 'U' if is_rna else 'T', 'U': 'A', 'T': 'A', 'N': 'A'}
    seq_list = list(seq.upper())
    for idx in random.sample(range(len(seq_list)), min(4, len(seq_list))):
        seq_list[idx] = swap_map.get(seq_list[idx], 'A')
    return "".join(seq_list)


def mutate_exact_2_pairs(seq: str, structure: str, seq_type: str = "RNA") -> str:
    allowed = ALLOWED_PAIRS_RNA if str(seq_type).upper() == "RNA" else ALLOWED_PAIRS_DNA
    pairs = parse_dot_bracket(structure)
    if not pairs:
        return random_mutate_exact_4nt(seq, seq_type)
    seq_list = list(seq.upper())
    for i, j in random.sample(pairs, min(2, len(pairs))):
        cand = [p for p in allowed if p != (seq_list[i], seq_list[j])]
        if cand:
            seq_list[i], seq_list[j] = random.choice(cand)
    return "".join(seq_list)


def structure_breaking_mutate(seq: str, structure: str, seq_type: str = "RNA") -> str:
    bases = ["A", "C", "G", "U"] if str(seq_type).upper() == "RNA" else ["A", "C", "G", "T"]
    pairs = parse_dot_bracket(structure)
    if not pairs:
        return random_mutate_exact_4nt(seq, seq_type)
    seq_list = list(seq.upper())
    for i, j in random.sample(pairs, min(2, len(pairs))):
        cand = [b for b in bases if b != seq_list[i]]
        if cand:
            seq_list[i] = random.choice(cand)
    return "".join(seq_list)


def generate_strictly_unique_seq_mutants(orig_seq: str, orig_type: str, struct_cache: dict = None, count: int = 4,
                                         mode: str = "paired_filtered") -> List[str]:
    if struct_cache is None:
        struct_cache = {}
    clean = orig_seq.strip().upper().replace("T", "U")
    if clean not in struct_cache:
        struct_cache[clean] = RNA.fold(clean)
    orig_struct, orig_mfe = struct_cache[clean]
    allowed = ALLOWED_PAIRS_RNA if str(orig_type).upper() == "RNA" else ALLOWED_PAIRS_DNA
    pairs = parse_dot_bracket(orig_struct)
    unique_mutants = set()

    if mode == "random":
        attempts = 0
        while len(unique_mutants) < count and attempts < 100:
            attempts += 1
            m = random_mutate_exact_4nt(orig_seq, orig_type)
            if m != orig_seq:
                unique_mutants.add(m)
        return list(unique_mutants) if unique_mutants else [orig_seq]

    if mode == "gc_preserving":
        attempts = 0
        while len(unique_mutants) < count and attempts < 100:
            attempts += 1
            m = gc_preserving_random_mutate(orig_seq, orig_type)
            if m != orig_seq:
                unique_mutants.add(m)
        return list(unique_mutants) if unique_mutants else [orig_seq]

    if mode == "structure_breaking":
        attempts = 0
        while len(unique_mutants) < count and attempts < 100:
            attempts += 1
            m = structure_breaking_mutate(orig_seq, orig_struct, orig_type)
            if m != orig_seq:
                unique_mutants.add(m)
        return list(unique_mutants) if unique_mutants else [orig_seq]

    if pairs:
        for _ in range(count * 35):
            if len(unique_mutants) >= count:
                break
            seq_list = list(orig_seq.upper())
            for i, j in random.sample(pairs, min(2, len(pairs))):
                cand = [p for p in allowed if p != (seq_list[i], seq_list[j])]
                if cand:
                    seq_list[i], seq_list[j] = random.choice(cand)
            mut_seq = "".join(seq_list)

            if mut_seq != orig_seq and mut_seq not in unique_mutants:
                if mode in ["paired_all", "paired_4nt", "paired"]:
                    unique_mutants.add(mut_seq)
                else:  # paired_filtered
                    m_struct, m_mfe = RNA.fold(mut_seq.strip().upper().replace("T", "U"))
                    if RNA.bp_distance(orig_struct, m_struct) <= 2 and abs(orig_mfe - m_mfe) <= 2.0:
                        unique_mutants.add(mut_seq)

    attempts = 0
    while len(unique_mutants) < count and attempts < 100:
        attempts += 1
        mut_seq = random_mutate_exact_4nt(orig_seq, orig_type)
        if mut_seq != orig_seq and mut_seq not in unique_mutants:
            unique_mutants.add(mut_seq)

    res = list(unique_mutants)
    return res if len(res) > 0 else [orig_seq]


def random_smiles_perturb(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles) if smiles else "")
    return Chem.MolToSmiles(mol, doRandom=True) if mol else (smiles or "")


def generate_strictly_unique_mol_mutants(orig_smi: str, precomputed_mutants: dict = None, count: int = 4,
                                         strategy: str = "bioisostere_filtered") -> List[str]:
    if precomputed_mutants is None:
        precomputed_mutants = {}

    strat_key = "breaking" if strategy in ["breaking", "chemistry_breaking"] else strategy
    cands = [m for m in precomputed_mutants.get(strat_key, {}).get(orig_smi, []) if m != orig_smi]
    unique_mols = set(cands[:count])

    attempts = 0
    while len(unique_mols) < count and attempts < 50:
        attempts += 1
        rnd_smi = random_smiles_perturb(orig_smi)
        if rnd_smi and rnd_smi != orig_smi and rnd_smi not in unique_mols:
            unique_mols.add(rnd_smi)
    res = list(unique_mols)
    return res if len(res) > 0 else [orig_smi]


def generate_exact_budget_augmentation(train_df: pd.DataFrame, mode: str, num_aug: int,
                                       struct_cache: dict, precomputed_mol_mutants: dict,
                                       ensure_cache_fn, seq_strategy: str = "paired_filtered",
                                       mol_strategy: str = "bioisostere_filtered",
                                       class_filter: str = "both", mut_seed: int = 42) -> pd.DataFrame:
    random.seed(mut_seed)
    aug_rows = []

    for _, row in train_df.iterrows():
        y_val = row['label']
        if class_filter == "positive_only" and y_val != 1:
            continue
        if class_filter == "negative_only" and y_val != 0:
            continue

        orig_seq, orig_type = row['sequence'], row['type']
        orig_smi = row['canonical_smiles']

        seq_cands = generate_strictly_unique_seq_mutants(orig_seq, orig_type, struct_cache, count=num_aug,
                                                         mode=seq_strategy) if mode in ["seq", "dual"] else [orig_seq]
        mol_cands = generate_strictly_unique_mol_mutants(orig_smi, precomputed_mol_mutants, count=num_aug,
                                                         strategy=mol_strategy) if mode in ["mol", "dual"] else [
            orig_smi]

        if not seq_cands:
            seq_cands = [orig_seq]
        if not mol_cands:
            mol_cands = [orig_smi]

        for i in range(num_aug):
            r = row.copy()
            if mode in ["seq", "dual"]:
                r['sequence'] = seq_cands[i % len(seq_cands)]
            if mode in ["mol", "dual"]:
                r['canonical_smiles'] = mol_cands[i % len(mol_cands)]
            aug_rows.append(r)

    res_df = pd.concat([train_df, pd.DataFrame(aug_rows)], ignore_index=True)
    if ensure_cache_fn is not None:
        ensure_cache_fn(res_df)
    return res_df