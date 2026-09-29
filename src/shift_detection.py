from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


_EPS = 1e-12


@dataclass(frozen=True)
class ShiftScoreConfig:
    """Configuration for robust shift scoring.

    robust_score = median_k((test_to_train_k - train_to_train_k) / train_to_train_k)
    where *_k is the mean/median kNN cosine distance for each test/train point.
    """

    k_values: Tuple[int, ...] = (1, 3, 5)
    aggregator: str = "median"  # "median" or "mean"


@dataclass(frozen=True)
class ShiftPolicyConfig:
    """Threshold configuration for adaptive augmentation policy."""

    score_mode: str = "robust_relative"  # "robust_relative" or "legacy_1nn_absolute"
    low_thresholds: Mapping[str, float] = None
    high_thresholds: Mapping[str, float] = None
    low_budget: int = 1
    high_budget: int = 4
    dual_strength_ratio: float = 0.9

    def __post_init__(self):
        if self.low_thresholds is None:
            object.__setattr__(self, "low_thresholds", {"sequence": 0.12, "protein": 0.12, "molecule": 0.25})
        if self.high_thresholds is None:
            object.__setattr__(self, "high_thresholds", {"sequence": 0.30, "protein": 0.30, "molecule": 0.60})


def _as_2d_float_array(embeddings: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape={arr.shape}")
    return arr


def normalize_embeddings(embeddings: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = _as_2d_float_array(embeddings)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > _EPS, norms, 1.0)
    return (arr / norms).astype(np.float64)


def _safe_knn_distances(reference: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    if len(reference) == 0 or len(query) == 0:
        return np.array([], dtype=np.float64)
    k_eff = max(1, min(k, len(reference)))
    model = NearestNeighbors(n_neighbors=k_eff, metric="cosine")
    model.fit(reference)
    distances, _ = model.kneighbors(query, return_distance=True)
    return distances


def _self_knn_distances(points: np.ndarray, k: int) -> np.ndarray:
    if len(points) <= 1:
        return np.array([], dtype=np.float64)
    k_eff = max(1, min(k + 1, len(points)))
    model = NearestNeighbors(n_neighbors=k_eff, metric="cosine")
    model.fit(points)
    distances, _ = model.kneighbors(points, return_distance=True)
    if distances.shape[1] <= 1:
        return np.array([], dtype=np.float64)
    return distances[:, 1:]


def _reduce(values: np.ndarray, mode: str) -> float:
    if values.size == 0:
        return 0.0
    if mode == "mean":
        return float(np.mean(values))
    return float(np.median(values))


def _compute_k_stats(train: np.ndarray, test: np.ndarray, k_values: Iterable[int], aggregator: str) -> Dict[int, Dict[str, float]]:
    stats: Dict[int, Dict[str, float]] = {}
    for k in sorted(set(int(k) for k in k_values if int(k) > 0)):
        test_to_train = _safe_knn_distances(train, test, k)
        train_to_train = _self_knn_distances(train, k)
        test_to_test = _self_knn_distances(test, k)

        per_point_test_to_train = np.mean(test_to_train, axis=1) if test_to_train.size else np.array([], dtype=np.float64)
        per_point_train_to_train = np.mean(train_to_train, axis=1) if train_to_train.size else np.array([], dtype=np.float64)
        per_point_test_to_test = np.mean(test_to_test, axis=1) if test_to_test.size else np.array([], dtype=np.float64)

        test_stat = _reduce(per_point_test_to_train, aggregator)
        train_ref = _reduce(per_point_train_to_train, aggregator)
        test_ref = _reduce(per_point_test_to_test, aggregator)

        ratio = test_stat / max(train_ref, _EPS)
        relative = (test_stat - train_ref) / max(train_ref, _EPS)

        stats[k] = {
            "test_to_train": test_stat,
            "train_to_train": train_ref,
            "test_to_test": test_ref,
            "ratio": ratio,
            "relative": relative,
        }
    return stats


def compute_shift_report(
    train_embeddings: np.ndarray | Sequence[Sequence[float]],
    test_embeddings: np.ndarray | Sequence[Sequence[float]],
    config: ShiftScoreConfig | None = None,
) -> Dict[str, Any]:
    """Compute robust shift diagnostics using leakage-safe train-reference kNN.

    Returns rich diagnostics including legacy 1NN absolute score for compatibility.
    """
    cfg = config or ShiftScoreConfig()
    train = normalize_embeddings(train_embeddings)
    test = normalize_embeddings(test_embeddings)

    k_stats = _compute_k_stats(train, test, cfg.k_values, cfg.aggregator)
    rel_values = [v["relative"] for v in k_stats.values()]
    ratio_values = [v["ratio"] for v in k_stats.values()]

    robust_relative = _reduce(np.asarray(rel_values, dtype=np.float64), cfg.aggregator)
    robust_ratio = _reduce(np.asarray(ratio_values, dtype=np.float64), cfg.aggregator)

    legacy_1nn = k_stats.get(1, {}).get("test_to_train", 0.0)

    return {
        "n_train": int(train.shape[0]),
        "n_test": int(test.shape[0]),
        "k_values": tuple(sorted(k_stats.keys())),
        "k_stats": k_stats,
        "score_semantics": "relative = (test_to_train - train_to_train) / max(train_to_train, eps)",
        "robust_relative_score": float(robust_relative),
        "robust_ratio_score": float(robust_ratio),
        "legacy": {
            "mean_1nn_distance": float(legacy_1nn),
            "score_semantics": "absolute mean distance from each test point to nearest train point",
        },
    }


class ShiftAwareAugmentationPolicy:
    """Adaptive policy using robust relative score by default.

    Decision levels:
    - score < low -> no augmentation (weak evidence)
    - low <= score < high -> budget=low_budget (moderate shift)
    - score >= high -> budget=high_budget (strong shift)
    """

    def __init__(self, config: ShiftPolicyConfig | None = None):
        self.config = config or ShiftPolicyConfig()

    def _extract_modality_score(self, report: Mapping[str, Any]) -> float:
        if self.config.score_mode == "legacy_1nn_absolute":
            return float(report.get("legacy", {}).get("mean_1nn_distance", 0.0))
        return float(report.get("robust_relative_score", 0.0))

    def _level(self, modality: str, score: float) -> Tuple[int, str]:
        low = float(self.config.low_thresholds.get(modality, 0.0))
        high = float(self.config.high_thresholds.get(modality, low))
        if score >= high:
            return self.config.high_budget, "strong"
        if score >= low:
            return self.config.low_budget, "moderate"
        return 0, "weak"

    def decide(self, modality_reports: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
        modality_scores: Dict[str, float] = {
            modality: self._extract_modality_score(report)
            for modality, report in modality_reports.items()
        }
        modality_levels: Dict[str, Dict[str, Any]] = {}
        for modality, score in modality_scores.items():
            budget, strength = self._level(modality, score)
            modality_levels[modality] = {
                "score": score,
                "budget": int(budget),
                "strength": strength,
                "low_threshold": float(self.config.low_thresholds.get(modality, 0.0)),
                "high_threshold": float(self.config.high_thresholds.get(modality, 0.0)),
            }

        active = [(m, d["score"], d["budget"]) for m, d in modality_levels.items() if d["budget"] > 0]
        active.sort(key=lambda x: x[1], reverse=True)

        if not active:
            return {
                "selected_mode": "none",
                "selected_budget": 0,
                "reason": "Weak shift evidence in all modalities",
                "score_mode": self.config.score_mode,
                "modalities": modality_levels,
            }

        if len(active) >= 2:
            m1, s1, b1 = active[0]
            m2, s2, b2 = active[1]
            if modality_levels[m1]["strength"] == "strong" and modality_levels[m2]["strength"] == "strong":
                return {
                    "selected_mode": "dual",
                    "selected_budget": int(max(b1, b2)),
                    "reason": f"Strong shift evidence in both {m1} and {m2}",
                    "score_mode": self.config.score_mode,
                    "modalities": modality_levels,
                }
            if s2 >= s1 * self.config.dual_strength_ratio:
                return {
                    "selected_mode": "dual",
                    "selected_budget": int(max(b1, b2)),
                    "reason": f"Comparable shift evidence in {m1} and {m2}",
                    "score_mode": self.config.score_mode,
                    "modalities": modality_levels,
                }

        best_modality, _, best_budget = active[0]
        return {
            "selected_mode": best_modality,
            "selected_budget": int(best_budget),
            "reason": f"Strongest shift evidence in {best_modality}",
            "score_mode": self.config.score_mode,
            "modalities": modality_levels,
        }


def decision_row_from_reports(
    protocol: str,
    fold: int,
    modality_reports: Mapping[str, Mapping[str, Any]],
    decision: Mapping[str, Any],
    unique_counts: Mapping[str, Mapping[str, int]],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "protocol": protocol,
        "fold": int(fold),
        "selected_mode": decision.get("selected_mode", "none"),
        "selected_budget": int(decision.get("selected_budget", 0)),
        "reason": decision.get("reason", ""),
        "score_mode": decision.get("score_mode", "robust_relative"),
    }

    for modality, report in modality_reports.items():
        prefix = modality.lower()
        counts = unique_counts.get(modality, {})
        row[f"{prefix}_train_unique"] = int(counts.get("train_unique", 0))
        row[f"{prefix}_test_unique"] = int(counts.get("test_unique", 0))
        row[f"{prefix}_robust_relative_score"] = float(report.get("robust_relative_score", 0.0))
        row[f"{prefix}_robust_ratio_score"] = float(report.get("robust_ratio_score", 0.0))
        row[f"{prefix}_legacy_1nn"] = float(report.get("legacy", {}).get("mean_1nn_distance", 0.0))

        thresholds = decision.get("modalities", {}).get(modality, {})
        row[f"{prefix}_threshold_low"] = float(thresholds.get("low_threshold", 0.0))
        row[f"{prefix}_threshold_high"] = float(thresholds.get("high_threshold", 0.0))
        row[f"{prefix}_strength"] = thresholds.get("strength", "weak")

        for k, stats in report.get("k_stats", {}).items():
            row[f"{prefix}_k{k}_test_to_train"] = float(stats.get("test_to_train", 0.0))
            row[f"{prefix}_k{k}_train_to_train"] = float(stats.get("train_to_train", 0.0))
            row[f"{prefix}_k{k}_test_to_test"] = float(stats.get("test_to_test", 0.0))
            row[f"{prefix}_k{k}_relative"] = float(stats.get("relative", 0.0))
            row[f"{prefix}_k{k}_ratio"] = float(stats.get("ratio", 0.0))

    return row
