"""Reusable extension point for RNA/peptide–protein interaction benchmarks.

This script intentionally does not download data. It validates schema/config and
provides a reproducible entry point for robust shift-aware evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.encoders import kmer_freq_with_type_bit, protein_conjoint_triad
from src.shift_detection import ShiftAwareAugmentationPolicy, ShiftPolicyConfig, ShiftScoreConfig, compute_shift_report


@dataclass
class SequenceProteinConfig:
    dataset_path: str
    sequence_col: str = "sequence"
    protein_col: str = "protein_sequence"
    label_col: str = "label"
    protocol: str = "Stratified"  # Stratified | Sequence-Disjoint | Protein-Disjoint
    n_splits: int = 5
    seed: int = 42


REQUIRED_COLUMNS = ["sequence", "protein_sequence", "label"]


def _build_splits(df: pd.DataFrame, cfg: SequenceProteinConfig):
    y = df[cfg.label_col].astype(int).to_numpy()
    if cfg.protocol == "Stratified":
        return list(StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.seed).split(df, y))
    if cfg.protocol == "Sequence-Disjoint":
        return list(GroupKFold(n_splits=cfg.n_splits).split(df, y, groups=df[cfg.sequence_col]))
    if cfg.protocol == "Protein-Disjoint":
        return list(GroupKFold(n_splits=cfg.n_splits).split(df, y, groups=df[cfg.protein_col]))
    raise ValueError(f"Unknown protocol: {cfg.protocol}")


def run(cfg: SequenceProteinConfig) -> Dict[str, float]:
    path = Path(cfg.dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Provide CSV with columns {REQUIRED_COLUMNS}. "
            "For RNA–protein, set sequence to RNA string; for peptide–protein, set sequence to peptide AA string."
        )

    df = pd.read_csv(path)
    missing = [c for c in [cfg.sequence_col, cfg.protein_col, cfg.label_col] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Expected schema: sequence, protein_sequence, label "
            "(+ optional sequence_id/protein_id for downstream analysis)."
        )

    seq_unique = list(dict.fromkeys(df[cfg.sequence_col].astype(str)))
    prot_unique = list(dict.fromkeys(df[cfg.protein_col].astype(str)))
    seq_cache = {s: e for s, e in zip(seq_unique, kmer_freq_with_type_bit(seq_unique))}
    prot_cache = {p: e for p, e in zip(prot_unique, protein_conjoint_triad(prot_unique))}

    folds = _build_splits(df, cfg)
    score_cfg = ShiftScoreConfig(k_values=(1, 3, 5), aggregator="median")
    policy = ShiftAwareAugmentationPolicy(
        ShiftPolicyConfig(
            score_mode="robust_relative",
            low_thresholds={"sequence": 0.12, "protein": 0.12},
            high_thresholds={"sequence": 0.30, "protein": 0.30},
            low_budget=1,
            high_budget=4,
            dual_strength_ratio=0.90,
        )
    )

    mode_counts = {"none": 0, "sequence": 0, "protein": 0, "dual": 0}
    for tr_idx, te_idx in folds:
        tr = df.iloc[tr_idx]
        te = df.iloc[te_idx]
        seq_tr = [seq_cache[s] for s in dict.fromkeys(tr[cfg.sequence_col].astype(str))]
        seq_te = [seq_cache[s] for s in dict.fromkeys(te[cfg.sequence_col].astype(str))]
        prot_tr = [prot_cache[p] for p in dict.fromkeys(tr[cfg.protein_col].astype(str))]
        prot_te = [prot_cache[p] for p in dict.fromkeys(te[cfg.protein_col].astype(str))]

        decision = policy.decide(
            {
                "sequence": compute_shift_report(seq_tr, seq_te, score_cfg),
                "protein": compute_shift_report(prot_tr, prot_te, score_cfg),
            }
        )
        mode_counts[decision["selected_mode"]] = mode_counts.get(decision["selected_mode"], 0) + 1

    return mode_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extension point for RNA/peptide–protein shift-aware benchmark")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--protocol", type=str, default="Stratified", choices=["Stratified", "Sequence-Disjoint", "Protein-Disjoint"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = SequenceProteinConfig(dataset_path=args.dataset, protocol=args.protocol, seed=args.seed)
    counts = run(config)
    print("Detector mode counts:", counts)
