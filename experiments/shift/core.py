"""Feature-only novelty diagnostics and a fixed small policy estimator."""
from __future__ import annotations
import numpy as np
from rdkit import DataStructs
from src.benchmark_data import canonical_smiles, edit_distance, molecule_info

FEATURE_COLUMNS = ("row_id", "type", "sequence", "canonical_smiles")
TRAIN_COLUMNS = (*FEATURE_COLUMNS, "label")
ACTIONS = ("none", "sequence", "molecule", "dual")
TOL = 1e-12

def features_only(frame):
    """Projection at the trusted orchestration boundary."""
    return frame.loc[:, list(FEATURE_COLUMNS)].copy()

def require_features(frame):
    if set(frame.columns) != set(FEATURE_COLUMNS) or frame.empty:
        raise ValueError("Expected nonempty feature-only frame; labels/metadata forbidden")
    if frame[list(FEATURE_COLUMNS)].isna().any().any() or frame.row_id.duplicated().any():
        raise ValueError("Missing features or duplicate row IDs")
    for r in frame.itertuples():
        alphabet = "ACGT" if r.type == "DNA" else "ACGU" if r.type == "RNA" else ""
        if not alphabet or not isinstance(r.sequence, str) or not r.sequence or set(r.sequence) - set(alphabet):
            raise ValueError("Invalid sequence/type")
        canonical_smiles(r.canonical_smiles)

def shift_report(reference, target):
    require_features(reference)
    require_features(target)
    seq_ref = sorted(set(zip(reference.type, reference.sequence)))
    seq_target = sorted(set(zip(target.type, target.sequence)))
    ref_by_type = {t: [s for typ, s in seq_ref if typ == t] for t in ("DNA", "RNA")}
    seq_dist, missing = [], 0
    for typ, query in seq_target:
        candidates = ref_by_type[typ]
        missing += not bool(candidates)
        seq_dist.append(min((edit_distance(query, s) / max(len(query), len(s)) for s in candidates), default=1.0))
    ref_mols = sorted({canonical_smiles(s) for s in reference.canonical_smiles})
    target_mols = sorted({canonical_smiles(s) for s in target.canonical_smiles})
    fps = [molecule_info(s)[0] for s in ref_mols]
    mol_dist = [1.0 - max(DataStructs.BulkTanimotoSimilarity(molecule_info(s)[0], fps)) for s in target_mols]
    def describe(values):
        a = np.asarray(values, dtype=float)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite distances")
        return {"median": float(np.median(a)), "q90": float(np.quantile(a, .9)),
                "zero_distance_fraction": float(np.mean(a == 0)), "target_unique": len(a)}
    seq, mol = describe(seq_dist), describe(mol_dist)
    seq.update(reference_unique=len(seq_ref), missing_reference_type=missing,
               exact_overlap_fraction=len(set(seq_ref) & set(seq_target)) / len(seq_target),
               target_rna_fraction=sum(t == "RNA" for t, _ in seq_target) / len(seq_target))
    mol.update(reference_unique=len(ref_mols),
               exact_overlap_fraction=len(set(ref_mols) & set(target_mols)) / len(target_mols))
    return {"z": [seq["median"], mol["median"]], "sequence": seq, "molecule": mol}

def choose(gains):
    values = np.asarray(gains, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or abs(values[0]) > TOL:
        raise ValueError("Expected four finite gains with zero none gain")
    best = float(values.max())
    if best <= TOL:
        return "none"
    return next(a for a, value in zip(ACTIONS[1:], values[1:]) if best - value <= TOL)

def fit_policy(episodes):
    """Only inner scores and descriptors; no outer object is accepted here."""
    episodes = sorted(episodes, key=lambda e: e["episode_id"])
    if len(episodes) < 3 or len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("Need at least three uniquely identified inner episodes")
    z = np.asarray([e["z"] for e in episodes], dtype=float)
    scores = np.asarray([[e["auc"][a] for a in ACTIONS] for e in episodes], dtype=float)
    if z.shape != (len(episodes), 2) or not np.isfinite(z).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid policy training data")
    if (z < 0).any() or (z > 1).any() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Descriptors and AUC must be in [0,1]")
    gains = scores - scores[:, :1]
    mean, scale = z.mean(axis=0), z.std(axis=0)
    active = scale > TOL
    scale = np.where(active, scale, 1.0)
    return {"episode_ids": [e["episode_id"] for e in episodes], "z": z.tolist(),
            "gains": gains.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
            "active": active.tolist(), "k": 3, "constant_gains": gains.mean(axis=0).tolist()}

def decide(policy, z):
    """No protocol name, labels or outer scores are accepted."""
    z = np.asarray(z, dtype=float)
    if z.shape != (2,) or not np.isfinite(z).all() or (z < 0).any() or (z > 1).any():
        raise ValueError("Expected two finite novelty descriptors in [0,1]")
    training = np.asarray(policy["z"])
    active = np.asarray(policy["active"], dtype=bool)
    if active.any():
        distances = np.linalg.norm(((training - z) / np.asarray(policy["scale"]))[:, active], axis=1)
        order = sorted(range(len(distances)), key=lambda i: (distances[i], policy["episode_ids"][i]))[:policy["k"]]
        weights = 1 / (1 + distances[order])
        weights /= weights.sum()
        gains = weights @ np.asarray(policy["gains"])[order]
        neighbors = [{"episode_id": policy["episode_ids"][i], "distance": float(distances[i]),
                      "weight": float(w)} for i, w in zip(order, weights)]
    else:
        gains, neighbors = np.asarray(policy["constant_gains"]), []
    return {"shift_aware": choose(gains), "without_shift": choose(policy["constant_gains"]),
            "predicted_gains": dict(zip(ACTIONS, map(float, gains))), "neighbors": neighbors,
            "outside_training_range": bool(((z < training.min(axis=0)) | (z > training.max(axis=0))).any()),
            "constant_features_fallback": not bool(active.any())}
