import random
from typing import List, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem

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


def _mutate(sequence, seq_type, strategy):
    from src.benchmark_augmentation import mutate_sequence
    return mutate_sequence(sequence, seq_type, strategy, random)


def random_mutate_exact_4nt(seq, seq_type="RNA"):
    return _mutate(seq, seq_type, "random")


def gc_preserving_random_mutate(seq, seq_type="RNA"):
    return _mutate(seq, seq_type, "gc_preserving")


def mutate_exact_2_pairs(seq, structure, seq_type="RNA"):
    from src.benchmark_augmentation import hamming
    allowed = ALLOWED_PAIRS_RNA if seq_type.upper() == "RNA" else ALLOWED_PAIRS_DNA
    pairs = parse_dot_bracket(structure)
    if len(pairs) < 2:
        return None
    out = list(seq)
    for i, j in random.sample(pairs, 2):
        candidates = [p for p in allowed if p[0] != seq[i] and p[1] != seq[j]]
        out[i], out[j] = random.choice(candidates)
    result = "".join(out)
    assert hamming(seq, result) == 4
    return result


def structure_breaking_mutate(seq, structure, seq_type="RNA"):
    return _mutate(seq, seq_type, "structure_breaking")


def generate_strictly_unique_seq_mutants(orig_seq, orig_type, struct_cache=None, count=4,
                                         mode="paired_filtered", seed=42):
    from src.benchmark_augmentation import sequence_candidates
    aliases = {"paired": "paired_all", "paired_4nt": "paired_all"}
    result, _ = sequence_candidates(orig_seq, orig_type, aliases.get(mode, mode), seed, count)
    return list(result)


def random_smiles_perturb(smiles, seed=42):
    from src.benchmark_data import canonical_smiles
    mol = Chem.MolFromSmiles(canonical_smiles(smiles))
    return Chem.MolToRandomSmilesVect(mol, 1, randomSeed=seed)[0]


def generate_strictly_unique_mol_mutants(orig_smi, precomputed_mutants=None, count=4,
                                         strategy="bioisostere_filtered", seed=42):
    from src.benchmark_augmentation import molecular_pool
    strategy = "breaking" if strategy == "chemistry_breaking" else strategy
    if strategy == "smiles_random":
        return [random_smiles_perturb(orig_smi, seed)]
    pool, _ = molecular_pool(orig_smi, strategy)
    candidates = list(pool)
    random.Random(seed).shuffle(candidates)
    return candidates[:count]


def generate_exact_budget_augmentation(train_df, mode, num_aug, struct_cache,
                                       precomputed_mol_mutants, ensure_cache_fn,
                                       seq_strategy="paired_filtered", mol_strategy="bioisostere_filtered",
                                       class_filter="both", mut_seed=42, guard=None):
    """Retired name: budgets are caps, never padded with duplicate fallbacks."""
    from src.benchmark_augmentation import augment
    if guard is None:
        raise ValueError("Augmentation requires an explicit held-out leakage guard. "
                         "Use the audited Exp1-6 pipeline; the Exp7 research adapter needs migration.")
    source = train_df.copy()
    if "row_id" not in source:
        source["row_id"] = range(len(source))
    result, stats, _ = augment(source, mode, num_aug, seq_strategy, mol_strategy,
                               class_filter, mut_seed, guard=guard)
    result.attrs["augmentation_stats"] = stats
    if ensure_cache_fn is not None:
        ensure_cache_fn(result)
    return result
