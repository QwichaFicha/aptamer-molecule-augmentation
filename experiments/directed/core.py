"""Train-only parent scoring and selection."""
import numpy as np
import pandas as pd


def isolation_scores(train_sequences, similarities):
    """Rows/columns of similarities must follow the sorted unique train strings."""
    sequences = sorted(set(train_sequences))
    if len(sequences) < 2 or similarities.shape != (len(sequences), len(sequences)):
        raise ValueError("Need at least two unique training sequences and their square matrix.")
    nearest = np.asarray(similarities, dtype=float).copy()
    if not np.isfinite(nearest).all():
        raise ValueError("Nonfinite train similarity.")
    np.fill_diagonal(nearest, -np.inf)
    neighbors = nearest.argmax(axis=1)
    distance = 1.0 - nearest[np.arange(len(sequences)), neighbors]
    # Fixed rank transform. Ties receive the same weight, with all weights in [1,5].
    percentile = (pd.Series(distance).rank(method="average").to_numpy() - 1) / (len(sequences)-1)
    return pd.DataFrame({
        "sequence": sequences,
        "nearest_other_train": [sequences[i] for i in neighbors],
        "isolation": distance,
        "weight": 1.0 + 4.0 * percentile,
    })


def eligible_parents(train):
    """Use one representative of each concordantly labelled training pair."""
    keyed = train.assign(_sequence_key=train.sequence.str.upper().str.replace("U", "T", regex=False))
    keys = ["type", "_sequence_key", "canonical_smiles"]
    concordant = keyed.groupby(keys)["label"].transform("nunique").eq(1)
    return (keyed.loc[concordant].sort_values("row_id").drop_duplicates(keys)
            .drop(columns="_sequence_key").reset_index(drop=True))


def common_budget(pools):
    """Use half the smallest available class pool so selection can change composition."""
    budget = {label: min(int(pool.label.eq(label).sum()) for pool in pools.values()) // 2
              for label in (0, 1)}
    if min(budget.values()) == 0:
        raise ValueError("Insufficient accepted candidates for the fixed class budget.")
    return budget


def select_parents(pool, scores, budget, policy, seed):
    """Only train-derived candidate columns and scores enter this function."""
    if policy not in ("ordinary", "random", "directed"):
        raise ValueError(policy)
    weights = scores.set_index("sequence").weight.to_dict()
    selected = []
    for label, count in sorted(budget.items()):
        candidates = pool.loc[pool.label.eq(label)].sort_values("candidate_id")
        if count > len(candidates):
            raise ValueError("Selection budget exceeds available candidates.")
        rng = np.random.default_rng(np.random.SeedSequence([seed, label]))
        if policy == "ordinary":
            selected.extend(rng.choice(candidates.index.to_numpy(), count, replace=False).tolist())
            continue
        remaining = {s: list(group.index) for s, group in candidates.groupby("parent_sequence", sort=True)}
        for _ in range(count):
            names = list(remaining)
            mass = np.array([weights[s] if policy == "directed" else 1.0 for s in names])
            sequence = names[int(rng.choice(len(names), p=mass/mass.sum()))]
            members = remaining[sequence]
            selected.append(members.pop(int(rng.integers(len(members)))))
            if not members:
                del remaining[sequence]
    return pool.loc[selected].sort_values("candidate_id").reset_index(drop=True)
