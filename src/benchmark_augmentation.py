"""Deterministic, bounded augmentation with no hidden fallback or padding."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from itertools import product
import random
import threading

import numpy as np
import pandas as pd
import RNA
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Crippen

from src.augmenters import COMPILED_BIOISO, COMPILED_BREAKING, parse_dot_bracket, ALLOWED_PAIRS_RNA, ALLOWED_PAIRS_DNA
from src.benchmark_data import canonical_smiles, digest, molecule_info, pair_key

_FOLD_LOCK = threading.Lock()
SEQ_STRATEGIES = ("random", "gc_preserving", "paired_all", "paired_filtered", "structure_breaking")
MOL_STRATEGIES = ("bioisostere_all", "bioisostere_filtered", "breaking", "smiles_random")


def stable_seed(*parts):
    return int(digest(parts)[:8], 16) % (2**31 - 1)


@lru_cache(maxsize=100000)
def fold_sequence(sequence, seq_type):
    # ViennaRNA parameter loaders change global state; serialize and always set it.
    with _FOLD_LOCK:
        if seq_type == "DNA":
            RNA.params_load_DNA_Mathews2004()
        elif seq_type == "RNA":
            RNA.params_load_RNA_Turner2004()
        else:
            raise ValueError(f"Unknown sequence type: {seq_type}")
        try:
            return RNA.fold_compound(sequence).mfe()
        finally:
            RNA.params_load_RNA_Turner2004()


def hamming(a, b):
    if len(a) != len(b):
        raise ValueError("Hamming distance requires equal lengths")
    return sum(x != y for x, y in zip(a, b))


def mutate_sequence(sequence, seq_type, strategy, rng):
    if strategy not in SEQ_STRATEGIES:
        raise ValueError(f"Unknown sequence strategy: {strategy}")
    if len(sequence) < 4:
        return None
    bases = "ACGU" if seq_type == "RNA" else "ACGT"
    out = list(sequence)
    if strategy in ("random", "gc_preserving"):
        for pos in rng.sample(range(len(sequence)), 4):
            choices = [b for b in bases if b != sequence[pos]]
            if strategy == "gc_preserving":
                choices = [b for b in choices if (b in "GC") == (sequence[pos] in "GC")]
            out[pos] = rng.choice(choices)
    else:
        structure, _ = fold_sequence(sequence, seq_type)
        pairs = parse_dot_bracket(structure)
        if len(pairs) < 2:
            return None  # Ineligible parent, not an unconstrained mutation.
        allowed = ALLOWED_PAIRS_RNA if seq_type == "RNA" else ALLOWED_PAIRS_DNA
        for i, j in rng.sample(pairs, 2):
            pool = product(bases, repeat=2) if strategy == "structure_breaking" else allowed
            choices = [p for p in pool if p[0] != sequence[i] and p[1] != sequence[j]
                       and (strategy != "structure_breaking" or p not in allowed)]
            if not choices:
                return None
            out[i], out[j] = rng.choice(choices)
    mutated = "".join(out)
    if hamming(sequence, mutated) != 4:
        raise AssertionError("Mutation budget violated")
    return mutated


def sequence_fidelity(original, mutated, seq_type):
    os, oe = fold_sequence(original, seq_type)
    ms, me = fold_sequence(mutated, seq_type)
    return {"hamming": hamming(original, mutated), "bp_distance": int(RNA.bp_distance(os, ms)),
            "delta_mfe": abs(float(oe) - float(me)),
            "structure_similarity": 1 - hamming(os, ms) / len(os)}


def molecule_fidelity(original, mutated):
    a, b = Chem.MolFromSmiles(original), Chem.MolFromSmiles(mutated)
    return {"tanimoto": DataStructs.TanimotoSimilarity(molecule_info(original)[0], molecule_info(mutated)[0]),
            "delta_mw": abs(Descriptors.MolWt(a) - Descriptors.MolWt(b)),
            "delta_logp": abs(Crippen.MolLogP(a) - Crippen.MolLogP(b))}


@lru_cache(maxsize=10000)
def molecular_pool(smiles, strategy):
    if strategy not in MOL_STRATEGIES:
        raise ValueError(f"Unknown molecule strategy: {strategy}")
    original = canonical_smiles(smiles)
    mol = Chem.MolFromSmiles(original)
    if strategy == "smiles_random":
        return (), {"reaction_products": 0, "invalid_products": 0}
    reactions = COMPILED_BREAKING if strategy == "breaking" else COMPILED_BIOISO
    candidates, stats = set(), Counter()
    for reaction in reactions:
        for products in reaction.RunReactants((mol,)):
            stats["reaction_products"] += 1
            try:
                candidate = products[0]
                Chem.SanitizeMol(candidate)
                value = canonical_smiles(Chem.MolToSmiles(candidate, isomericSmiles=True))
            except (ValueError, RuntimeError):
                stats["invalid_products"] += 1
                continue
            if value == original:
                stats["identity_products"] += 1
                continue
            if value in candidates:
                stats["duplicate_products"] += 1
            candidates.add(value)
    if strategy == "bioisostere_filtered":
        accepted = set()
        for candidate in sorted(candidates):
            f = molecule_fidelity(original, candidate)
            if f["tanimoto"] >= 0.60 and f["delta_mw"] <= 50 and f["delta_logp"] <= 0.80:
                accepted.add(candidate)
            else:
                stats["fidelity_rejected_products"] += 1
        candidates = accepted
    return tuple(sorted(candidates)), dict(stats)


@lru_cache(maxsize=20000)
def sequence_candidates(sequence, seq_type, strategy, seed, count, max_attempts=128):
    rng, candidates, stats = random.Random(seed), [], Counter()
    seen = set()
    for _ in range(max_attempts):
        if len(candidates) >= count:
            break
        stats["sequence_attempts"] += 1
        value = mutate_sequence(sequence, seq_type, strategy, rng)
        if value is None:
            stats["sequence_ineligible"] += 1
            break
        if value in seen:
            stats["sequence_duplicate_candidates"] += 1
            continue
        seen.add(value)
        fidelity = sequence_fidelity(sequence, value, seq_type)
        if strategy == "paired_filtered" and (fidelity["bp_distance"] > 2 or fidelity["delta_mfe"] > 2):
            stats["sequence_fidelity_rejected"] += 1
            continue
        candidates.append(value)
    return candidates, stats


def augment(train, mode, ratio, seq_strategy="paired_filtered", mol_strategy="bioisostere_filtered",
            class_filter="both", seed=42, guard=None, candidate_limit=16, max_attempts=128):
    """ratio is an upper bound per eligible parent; accepted unique pairs only.

    Dual means both entities change in the same synthetic interaction. Pools and
    their order are independent of model, experiment, requested ratio and class.
    Explicit duplicate and Random-SMILES controls retain repeated graph inputs.
    """
    if mode not in ("none", "seq", "mol", "dual", "duplicate"):
        raise ValueError(f"Unknown augmentation mode: {mode}")
    if not isinstance(ratio, int) or ratio < 0:
        raise ValueError("ratio must be a nonnegative integer")
    if ratio > candidate_limit:
        raise ValueError("ratio exceeds prespecified candidate_limit")
    if class_filter not in ("both", "positive_only", "negative_only"):
        raise ValueError(f"Unknown class filter: {class_filter}")
    if seq_strategy not in SEQ_STRATEGIES or mol_strategy not in MOL_STRATEGIES:
        raise ValueError("Unknown augmentation strategy")
    if mode == "dual" and mol_strategy == "smiles_random":
        raise ValueError("Dual requires a changed molecular graph")
    base = train.copy().reset_index(drop=True)
    base["is_synthetic"] = False
    base["parent_row_id"] = base.row_id
    records, stats = [], Counter()
    stats.update({"original_rows": len(base), "requested_rows": 0, "accepted_rows": 0,
                  "fallback_rows": 0, "attempted_pairs": 0, "parents_with_accepted": 0})
    seen = set(map(pair_key, base.to_dict("records")))
    synthetic_labels, conflicting_synthetic = {}, set()
    if mode == "none" or ratio == 0:
        return base, dict(stats), pd.DataFrame()
    for row in base.to_dict("records"):
        if class_filter == "positive_only" and row["label"] != 1:
            continue
        if class_filter == "negative_only" and row["label"] != 0:
            continue
        stats["requested_rows"] += ratio
        seq, smi, typ = row["sequence"], row["canonical_smiles"], row["type"]
        parent_seed = stable_seed(seed, pair_key(row))
        if mode in ("seq", "dual"):
            seqs, local = sequence_candidates(seq, typ, seq_strategy, stable_seed(seed, seq, typ, "seq", seq_strategy),
                                             candidate_limit, max_attempts)
            stats.update(local)
        else:
            seqs = [seq]
        if mode in ("mol", "dual"):
            if mol_strategy == "smiles_random":
                mols = list(Chem.MolToRandomSmilesVect(Chem.MolFromSmiles(smi), candidate_limit,
                                                    randomSeed=stable_seed(parent_seed, "smiles")))
            else:
                pool, local = molecular_pool(smi, mol_strategy)
                stats.update(local)  # exposure-weighted counts, also retain per-parent logs below
                mols = list(pool)
                random.Random(stable_seed(seed, smi, "mol", mol_strategy)).shuffle(mols)
        else:
            mols = [smi]
        if not seqs or not mols:
            stats["parents_without_candidates"] += 1
            continue
        if mode == "duplicate":
            candidates = [(seq, smi)] * ratio
        elif mode == "dual":
            # Deterministic diagonal-first traversal, both entities must change.
            candidates = [(seqs[i % len(seqs)], mols[i % len(mols)]) for i in range(max(len(seqs), len(mols)))]
            candidates += [(s, m) for s in seqs for m in mols if (s, m) not in candidates]
        else:
            candidates = list(product(seqs, mols))
        accepted = 0
        for new_seq, new_smi in candidates:
            if accepted >= ratio:
                break
            stats["attempted_pairs"] += 1
            new = dict(row, sequence=new_seq, canonical_smiles=new_smi, is_synthetic=True)
            key = pair_key(new)
            explicit_control = mode == "duplicate" or (mode == "mol" and mol_strategy == "smiles_random")
            if not explicit_control and key in seen:
                if key in synthetic_labels and synthetic_labels[key] != new["label"]:
                    conflicting_synthetic.add(key)
                    stats["conflicting_synthetic_pair_encounters"] += 1
                stats["duplicate_or_conflicting_training_pair"] += 1
                continue
            rejection = guard.rejection(new) if guard else None
            if rejection:
                stats[rejection] += 1
                continue
            seen.add(key)
            if not explicit_control:
                synthetic_labels[key] = new["label"]
            fidelity = {}
            if mode in ("seq", "dual"):
                fidelity.update(sequence_fidelity(seq, new_seq, typ))
            if mode in ("mol", "dual"):
                fidelity.update(molecule_fidelity(smi, new_smi))
            new.update(fidelity)
            records.append(new)
            accepted += 1
        stats["parents_with_accepted"] += int(accepted > 0)
    # Never resolve opposing inherited labels by accepting whichever parent was
    # visited first. Remove all retained synthetic representatives of that pair.
    before_conflict_removal = len(records)
    records = [r for r in records if pair_key(r) not in conflicting_synthetic]
    stats["conflicting_synthetic_rows_removed"] = before_conflict_removal - len(records)
    stats["parents_with_accepted"] = len({r["parent_row_id"] for r in records})
    extra = pd.DataFrame(records)
    stats["accepted_rows"] = len(extra)
    stats["unfilled_budget"] = stats["requested_rows"] - len(extra)
    stats["acceptance_per_attempted_pair"] = len(extra) / max(1, stats["attempted_pairs"])
    stats["realized_ratio"] = len(extra) / max(1, len(base))
    stats["added_positive"] = sum(r["label"] == 1 for r in records)
    stats["added_negative"] = sum(r["label"] == 0 for r in records)
    stats["unique_added_pairs"] = len(set(map(pair_key, records)))
    stats["unique_added_sequences"] = len({r["sequence"] for r in records})
    stats["unique_added_molecules"] = len({canonical_smiles(r["canonical_smiles"]) for r in records})
    return pd.concat([base, extra], ignore_index=True) if records else base, dict(stats), extra


def balanced_sample_weights(train):
    """Fix each class's total effective weight to half the training mass."""
    counts = train.label.value_counts()
    if set(counts.index) != {0, 1}:
        raise ValueError("Training needs both classes")
    return np.asarray([len(train) / (2 * counts[y]) for y in train.label], dtype=np.float32)
