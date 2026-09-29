from __future__ import annotations

import random
from typing import List


# Conservative amino-acid groups (coarse BLOSUM-like buckets)
_CONSERVATIVE_GROUPS = [
    "AVLIM",   # aliphatic
    "FYW",     # aromatic
    "STNQ",    # polar uncharged
    "KRH",     # basic
    "DE",      # acidic
    "CGP",     # special
]

_AA_TO_GROUP = {aa: group for group in _CONSERVATIVE_GROUPS for aa in group}
_STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def conservative_protein_mutants(sequence: str, count: int = 4, n_mutations: int = 2, seed: int | None = None) -> List[str]:
    """Generate conservative protein mutants via same-group substitutions."""
    seq = (sequence or "").upper()
    if len(seq) == 0:
        return [seq]

    rng = random.Random(seed)
    unique = set()
    attempts = 0
    max_attempts = max(30, count * 40)

    while len(unique) < count and attempts < max_attempts:
        attempts += 1
        chars = list(seq)
        mutable_positions = [i for i, aa in enumerate(chars) if aa in _STANDARD_AA and aa in _AA_TO_GROUP]
        if not mutable_positions:
            break
        for pos in rng.sample(mutable_positions, min(n_mutations, len(mutable_positions))):
            aa = chars[pos]
            group = _AA_TO_GROUP[aa]
            options = [cand for cand in group if cand != aa]
            if options:
                chars[pos] = rng.choice(options)
        mutant = "".join(chars)
        if mutant != seq:
            unique.add(mutant)

    if not unique:
        return [seq]
    return list(unique)
