"""Bounded protein substitutions; no labels, held-out data or structure claims.

Independent of the historical DNA/RNA augmentation and its ViennaRNA filters.
BLOSUM62 scores are evolutionary log-odds scores, not binding probabilities.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
from types import MappingProxyType


AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
MATRIX_PATH = Path(__file__).with_name("matrices") / "BLOSUM62.txt"
MATRIX_SHA256 = "85510d3846ee6d5f4778e425cf8daf6e0dbb889b306f2d13434e1254780efb40"


@lru_cache(maxsize=1)
def blosum62():
    """Load the pinned NCBI matrix; restrict mutation choices to the 20 amino acids."""
    content = MATRIX_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != MATRIX_SHA256:
        raise ValueError("BLOSUM62 checksum mismatch; matrix version changed")
    lines = [line.split() for line in content.decode("ascii").splitlines()
             if line.strip() and not line.startswith("#")]
    alphabet = lines[0]
    values = {(row[0], aa): int(score) for row in lines[1:]
              for aa, score in zip(alphabet, row[1:], strict=True)}
    scores = {(a, b): values[a, b] for a in AMINO_ACIDS for b in AMINO_ACIDS}
    if any(scores[a, b] != scores[b, a] for a, b in scores):
        raise ValueError("BLOSUM62 must be symmetric")
    return MappingProxyType(scores)


def _integer(name, value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class ProteinAugmentation:
    strategy: str = "protein_blosum62"
    n_substitutions: int | None = None
    min_identity: float = 0.95
    min_blosum_score: int = 0
    sampling: str = "uniform"
    protected_residues: str = ""
    allow_unknown_x: bool = False
    min_total_substitution_score: int | None = None
    max_attempts: int = 128
    mutation_percent: float | None = None

    def __post_init__(self):
        if self.strategy not in {"protein_random", "protein_blosum62"}:
            raise ValueError("Unknown protein strategy")
        if self.mutation_percent is None:
            if self.n_substitutions is None:
                object.__setattr__(self, "n_substitutions", 2)
            _integer("n_substitutions", self.n_substitutions, 1)
        else:
            if self.n_substitutions is not None:
                raise ValueError("Select either n_substitutions or mutation_percent, not both")
            p = self.mutation_percent
            if type(p) not in (int, float) or not 0 < p <= 100:
                raise ValueError("mutation_percent must be a number in (0, 100]")
        _integer("max_attempts", self.max_attempts, 1)
        if isinstance(self.min_identity, bool) or not isinstance(self.min_identity, (int, float)):
            raise ValueError("min_identity must be numeric")
        if not math.isfinite(self.min_identity) or not 0 <= self.min_identity <= 1:
            raise ValueError("min_identity must lie in [0, 1]")
        if type(self.min_blosum_score) is not int or not 0 <= self.min_blosum_score <= 11:
            raise ValueError("Conservative min_blosum_score must be an integer in [0, 11]")
        if self.sampling not in {"uniform", "score_weighted"}:
            raise ValueError("sampling must be uniform or score_weighted")
        if self.strategy == "protein_random" and (self.sampling != "uniform" or self.min_blosum_score != 0):
            raise ValueError("Random substitutions are uniform; BLOSUM choice parameters do not apply")
        if not isinstance(self.protected_residues, str) or set(self.protected_residues) - set(AMINO_ACIDS):
            raise ValueError("protected_residues must contain standard uppercase amino acids")
        # Equivalent residue sets must have the same run identity and random stream.
        object.__setattr__(self, "protected_residues", "".join(sorted(set(self.protected_residues))))
        if type(self.allow_unknown_x) is not bool:
            raise ValueError("allow_unknown_x must be boolean")
        if self.min_total_substitution_score is not None and type(self.min_total_substitution_score) is not int:
            raise ValueError("min_total_substitution_score must be an integer or null")

    def substitutions_for_length(self, length: int) -> int:
        """Nearest whole count, ties up, minimum one. Apply hard filters separately."""
        _integer("length", length, 1)
        if self.n_substitutions is not None:
            return self.n_substitutions
        # Interpret decimal percentages exactly, including ties such as 0.29% of 5000.
        target = Fraction(str(self.mutation_percent)) * length / 100
        return max(1, math.floor(target + Fraction(1, 2)))


def normalize_protein(sequence, allow_unknown_x=False):
    if not isinstance(sequence, str) or not sequence.strip():
        raise ValueError("Protein sequence must be a nonempty string")
    sequence = sequence.strip().upper()
    allowed = set(AMINO_ACIDS + ("X" if allow_unknown_x else ""))
    invalid = set(sequence) - allowed
    if invalid:
        raise ValueError(f"Unsupported protein symbols: {sorted(invalid)}; no silent deletion or U-to-T mapping")
    return sequence


def protein_fidelity(original, mutated, allow_unknown_x=False):
    """Substitution diagnostics, NOT a structure or interaction fidelity estimate."""
    original = normalize_protein(original, allow_unknown_x)
    mutated = normalize_protein(mutated, allow_unknown_x)
    if len(original) != len(mutated):
        raise ValueError("Protein substitutions must preserve length")
    positions = [i for i, (a, b) in enumerate(zip(original, mutated)) if a != b]
    if any(original[i] == "X" or mutated[i] == "X" for i in positions):
        raise ValueError("Unknown X residues cannot be introduced or changed")
    scores = [blosum62()[original[i], mutated[i]] for i in positions]
    return {"hamming": len(positions), "identity": (len(original)-len(positions))/len(original),
            "changed_positions": positions, "substitution_scores": scores,
            "total_substitution_score": sum(scores),
            "min_substitution_score": min(scores) if scores else None}


def protein_candidates(sequence, config=None, *, seed=42, count=16, protected_positions=()):
    """Generate at most count distinct candidates from ONE parent, deterministically.

    protected_positions are zero-based indices in this parent, from training-only
    or externally supplied annotations. No test input, label or global RNG is used.
    Too few mutable residues / a stricter identity cap yields zero candidates;
    constraints are never relaxed and unchanged copies are never used as padding.
    """
    if config is None:
        config = ProteinAugmentation()
    elif isinstance(config, dict):
        config = ProteinAugmentation(**config)  # Reject unknown keys.
    if not isinstance(config, ProteinAugmentation):
        raise TypeError("config must be ProteinAugmentation or a parameter dictionary")
    _integer("seed", seed, 0)
    _integer("count", count, 0)
    sequence = normalize_protein(sequence, config.allow_unknown_x)
    positions = tuple(protected_positions)
    if any(type(i) is not int or not 0 <= i < len(sequence) for i in positions):
        raise ValueError("Protected positions must be zero-based integer indices within this parent")
    protected = sorted(set(positions))
    substitutions = config.substitutions_for_length(len(sequence))
    settings = asdict(config)
    if config.mutation_percent is None:
        # Preserve the original fixed-count audit format and reproducibility hashes.
        settings.pop("mutation_percent")
    stats = {"requested": count, "accepted": 0, "attempts": 0, "duplicate_candidates": 0,
             "filter_rejections": 0, "unfilled": count, "reason": None,
             "matrix_sha256": MATRIX_SHA256, "config": settings, "seed": seed,
             "parent_sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
             "protected_positions": protected}
    if config.mutation_percent is not None:
        stats.update(sequence_length=len(sequence), resolved_substitutions=substitutions,
                     resolved_percent=100 * substitutions / len(sequence))
    scores = blosum62()
    if count == 0:
        stats["reason"] = "zero_request"
        return [], stats
    identity = (len(sequence) - substitutions) / len(sequence)
    if identity < config.min_identity:
        stats["reason"] = "mutation_budget_exceeds_identity_cap"
        return [], stats
    options = {}
    for i, aa in enumerate(sequence):
        if i in protected or aa in config.protected_residues or aa == "X":
            continue
        replacements = [b for b in AMINO_ACIDS if b != aa and
                        (config.strategy == "protein_random" or scores[aa, b] >= config.min_blosum_score)]
        if replacements:
            options[i] = replacements
    stats["eligible_positions"] = len(options)
    if len(options) < substitutions:
        stats["reason"] = "insufficient_eligible_positions"
        return [], stats
    # Acceptance thresholds and attempt/output limits must not rerandomize proposals.
    # Equivalent fixed and percentage budgets share exactly the same proposals.
    generation_config = {k: v for k, v in settings.items()
                         if k not in {"min_identity", "min_total_substitution_score",
                                      "max_attempts", "mutation_percent"}}
    generation_config["n_substitutions"] = substitutions
    identity_payload = ["protein_substitutions_v1", seed, sequence, generation_config, protected]
    local_seed = int.from_bytes(hashlib.sha256(json.dumps(identity_payload, sort_keys=True,
                                allow_nan=False).encode()).digest(), "big")
    rng = random.Random(local_seed)
    seen, candidates = set(), []
    mutable = sorted(options)
    for _ in range(config.max_attempts):
        if len(candidates) == count:
            break
        stats["attempts"] += 1
        out = list(sequence)
        for i in rng.sample(mutable, substitutions):
            choices = options[i]
            if config.sampling == "score_weighted":
                # Heuristic weighting of accepted scores; not P(amino acid | parent).
                weights = [2.0 ** (scores[sequence[i], b] / 2.0) for b in choices]
                out[i] = rng.choices(choices, weights=weights, k=1)[0]
            else:
                out[i] = rng.choice(choices)
        value = "".join(out)
        if value in seen:
            stats["duplicate_candidates"] += 1
            continue
        seen.add(value)
        fidelity = protein_fidelity(sequence, value, config.allow_unknown_x)
        if (config.min_total_substitution_score is not None and
                fidelity["total_substitution_score"] < config.min_total_substitution_score):
            stats["filter_rejections"] += 1
            continue
        candidates.append({"sequence": value, **fidelity})
    stats["accepted"] = len(candidates)
    stats["unfilled"] = count - len(candidates)
    if stats["unfilled"]:
        stats["reason"] = "attempt_limit_reached"
    return candidates, stats
