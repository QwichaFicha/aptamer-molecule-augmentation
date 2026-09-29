import numpy as np

from src.shift_detection import (
    ShiftAwareAugmentationPolicy,
    ShiftPolicyConfig,
    ShiftScoreConfig,
    compute_shift_report,
    normalize_embeddings,
)


def _grid(center_x: float, center_y: float, n: int = 12, spread: float = 0.02):
    rng = np.random.default_rng(7)
    return np.column_stack([
        rng.normal(center_x, spread, size=n),
        rng.normal(center_y, spread, size=n),
    ])


def _policy():
    return ShiftAwareAugmentationPolicy(
        ShiftPolicyConfig(
            score_mode="robust_relative",
            low_thresholds={"sequence": 0.1, "molecule": 0.1},
            high_thresholds={"sequence": 0.3, "molecule": 0.3},
            low_budget=1,
            high_budget=4,
            dual_strength_ratio=0.9,
        )
    )


def test_no_shift_identical_distributions_prefers_none():
    train = _grid(1.0, 0.0)
    test = train.copy()
    report = compute_shift_report(train, test, ShiftScoreConfig(k_values=(1, 3, 5), aggregator="median"))

    decision = _policy().decide({"sequence": report, "molecule": report})
    assert decision["selected_mode"] == "none"
    assert decision["selected_budget"] == 0


def test_sequence_only_shift_selects_sequence():
    seq_train = _grid(1.0, 0.0)
    seq_test = _grid(-1.0, 0.0)
    mol_train = _grid(0.0, 1.0)
    mol_test = mol_train.copy()

    seq_report = compute_shift_report(seq_train, seq_test)
    mol_report = compute_shift_report(mol_train, mol_test)
    decision = _policy().decide({"sequence": seq_report, "molecule": mol_report})

    assert decision["selected_mode"] == "sequence"
    assert decision["selected_budget"] in (1, 4)


def test_molecule_only_shift_selects_molecule():
    seq_train = _grid(1.0, 0.0)
    seq_test = seq_train.copy()
    mol_train = _grid(0.0, 1.0)
    mol_test = _grid(0.0, -1.0)

    seq_report = compute_shift_report(seq_train, seq_test)
    mol_report = compute_shift_report(mol_train, mol_test)
    decision = _policy().decide({"sequence": seq_report, "molecule": mol_report})

    assert decision["selected_mode"] == "molecule"
    assert decision["selected_budget"] in (1, 4)


def test_dual_shift_selects_dual_when_both_modalities_strong():
    seq_train = _grid(1.0, 0.0)
    seq_test = _grid(-1.0, 0.0)
    mol_train = _grid(0.0, 1.0)
    mol_test = _grid(0.0, -1.0)

    seq_report = compute_shift_report(seq_train, seq_test)
    mol_report = compute_shift_report(mol_train, mol_test)
    decision = _policy().decide({"sequence": seq_report, "molecule": mol_report})

    assert decision["selected_mode"] == "dual"
    assert decision["selected_budget"] in (1, 4)


def test_empty_tiny_inputs_safe_and_deterministic():
    empty_train = np.zeros((0, 2), dtype=np.float32)
    tiny_test = np.array([[1.0, 0.0]], dtype=np.float32)
    report = compute_shift_report(empty_train, tiny_test)

    assert report["robust_relative_score"] == 0.0
    assert report["legacy"]["mean_1nn_distance"] == 0.0


def test_zero_norm_vectors_are_handled():
    arr = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    normed = normalize_embeddings(arr)
    assert np.all(np.isfinite(normed))
    report = compute_shift_report(arr, arr)
    assert np.isfinite(report["robust_relative_score"])
