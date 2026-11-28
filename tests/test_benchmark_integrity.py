import json
import random

import numpy as np
import pandas as pd
import pytest

from src.benchmark import Condition, experiment_plan, materialize_training, evaluation_lock, validate_cached_trial
from src.benchmark_augmentation import (augment, balanced_sample_weights, fold_sequence, hamming,
                                        mutate_sequence, sequence_candidates, sequence_fidelity)
from src.benchmark_data import (LeakageGuard, PROTOCOLS, build_splits, canonical_smiles, edit_distance,
                                entity_groups, load_dataset, stratified_subset)
from src.benchmark_models import encode_sequence, encode_molecule, fit_predict, metrics
from src.benchmark_reporting import paired_interval, summarize


def frame():
    return pd.DataFrame({"row_id": range(8), "type": ["RNA", "DNA"] * 4,
                         "sequence": ["GGGAAACCC", "CCCGGGAAA", "AAAGGGCCC", "GGGAAATTT",
                                      "CCCAAAGGG", "AAACCCGGG", "GGGCCCAAA", "TTTAAACCC"],
                         "canonical_smiles": ["CCO", "CCN", "CCCl", "CCC", "CCF", "COC", "CNC", "CCBr"],
                         "label": [0, 1, 0, 1, 0, 1, 0, 1]})


def config():
    return {"threads": 1, "max_length": 24, "lgbm_estimators": 3,
            "nn_updates": 2, "batch_size": 4, "device": "cpu", "candidate_limit": 4, "max_attempts": 12}


def reference_edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1]


def test_fast_edit_distance_matches_reference():
    rng = random.Random(3)
    for _ in range(200):
        a = "".join(rng.choices("ACGT", k=rng.randrange(20)))
        b = "".join(rng.choices("ACGT", k=rng.randrange(20)))
        assert edit_distance(a, b) == reference_edit(a, b)


def test_cleaning_excludes_all_conflicts_and_canonical_duplicates(tmp_path):
    df = frame()
    duplicate = df.iloc[[0]].copy()
    duplicate["canonical_smiles"] = "OCC"
    conflict = df.iloc[[1]].copy()
    conflict["label"] = 0
    path = tmp_path / "data.csv"
    pd.concat([df, duplicate, conflict]).to_csv(path, index=False)
    clean, audit, _ = load_dataset(path)
    assert len(clean) == 7
    assert audit["conflicting_pairs"] == 1
    assert len(audit["excluded_rows"]) == 3
    assert 1 not in set(clean.row_id)
    assert 9 not in set(clean.row_id)
    assert set(clean.label) == {0, 1}


def test_declared_type_and_length_are_validated(tmp_path):
    df = frame()
    df.loc[0, "sequence"] = "ACGT"
    df.loc[1, "sequence"] = "A" * 217
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    clean, audit, _ = load_dataset(path)
    assert {x["row_id"] for x in audit["excluded_rows"]} == {0, 1}


def test_type_encoding_does_not_depend_on_presence_of_uracil():
    rna = encode_sequence("ACGACG", "RNA", 10)
    dna = encode_sequence("ACGACG", "DNA", 10)
    assert np.array_equal(rna[:5], dna[:5])
    assert rna[5].sum() == 6 and dna[5].sum() == 0
    with pytest.raises(ValueError, match="truncation"):
        encode_sequence("ACGACG", "RNA", 4)


def test_invalid_smiles_fail_instead_of_zero_feature_vector():
    with pytest.raises(ValueError):
        encode_molecule("not a molecule")


@pytest.mark.parametrize("typ,seq", [("RNA", "GGGAAACCCGGGAAACCC"), ("DNA", "GGGAAACCCGGGAAACCC")])
@pytest.mark.parametrize("strategy", ["random", "gc_preserving", "paired_all", "paired_filtered", "structure_breaking"])
def test_exact_four_nucleotide_mutation_budget(typ, seq, strategy):
    for seed in range(20):
        mut = mutate_sequence(seq, typ, strategy, random.Random(seed))
        assert mut is not None
        assert hamming(seq, mut) == 4
        if strategy == "gc_preserving":
            assert sum(x in "GC" for x in seq) == sum(x in "GC" for x in mut)


def test_filtered_candidates_never_fall_back_to_unfiltered():
    seq = "GGGAAACCCGGGAAACCC"
    muts, stats = sequence_candidates(seq, "RNA", "paired_filtered", 1, 16)
    for mut in muts:
        f = sequence_fidelity(seq, mut, "RNA")
        assert f["bp_distance"] <= 2 and f["delta_mfe"] <= 2 and f["hamming"] == 4
    none, _ = sequence_candidates("AAAAAAAAAA", "RNA", "paired_filtered", 1, 4)
    assert none == []


def test_rna_and_dna_folding_cache_are_separate_and_order_independent():
    seq = "GGGAAACCCGGGAAACCC"
    fold_sequence.cache_clear()
    rna = fold_sequence(seq, "RNA")
    dna = fold_sequence(seq, "DNA")
    fold_sequence.cache_clear()
    assert fold_sequence(seq, "DNA") == dna
    assert fold_sequence(seq, "RNA") == rna


def test_guard_rejects_canonical_pair_without_using_labels():
    test = frame().iloc[[0]].drop(columns="label")
    guard = LeakageGuard(test, "Stratified")
    row = test.iloc[0].to_dict()
    row["canonical_smiles"] = "OCC"
    assert guard.rejection(row) == "heldout_pair"


def test_guard_rejects_sequence_cluster_crossing_and_TU_equivalence():
    test = frame().iloc[[0]].drop(columns="label")
    test["sequence"] = "ACGUACGUAC"
    guard = LeakageGuard(test, "Aptamer-Disjoint")
    row = dict(test.iloc[0], canonical_smiles="CCN", type="DNA", sequence="ACGTACGTAC")
    assert guard.rejection(row) == "heldout_sequence_cluster"
    row["sequence"] = "CCGTACGTAC"
    assert guard.rejection(row) == "heldout_sequence_cluster"


def test_guard_rejects_same_nonempty_scaffold_but_not_all_acyclic_molecules():
    test = frame().iloc[[0]].drop(columns="label")
    test["canonical_smiles"] = "Cc1ccccc1"
    guard = LeakageGuard(test, "Molecule-Disjoint")
    row = dict(test.iloc[0], canonical_smiles="Oc1ccccc1", sequence="AAAAACCCCC")
    assert guard.rejection(row) == "heldout_molecule_cluster"
    test["canonical_smiles"] = "CCO"
    guard = LeakageGuard(test, "Molecule-Disjoint")
    assert guard.rejection(dict(row, canonical_smiles="CCN")) is None


def test_augmentation_is_repeatable_and_does_not_mutate_global_rng():
    train = frame()
    random.seed(8)
    before = random.getstate()
    a, sa, _ = augment(train, "seq", 2, seq_strategy="random", seed=9, candidate_limit=4)
    b, sb, _ = augment(train, "seq", 2, seq_strategy="random", seed=9, candidate_limit=4)
    pd.testing.assert_frame_equal(a, b)
    assert sa == sb
    assert before == random.getstate()
    assert train.columns.tolist() == frame().columns.tolist()


def test_no_molecular_products_means_no_synthetic_rows():
    df = frame().iloc[[0]].copy()
    df["canonical_smiles"] = "C"
    result, stats, extra = augment(df, "mol", 4)
    assert len(result) == 1 and extra.empty
    assert stats["accepted_rows"] == 0 and stats["unfilled_budget"] == 4


def test_unknown_strategies_fail_closed():
    with pytest.raises(ValueError):
        augment(frame(), "sequence_typo", 1)
    with pytest.raises(ValueError):
        augment(frame(), "seq", 1, seq_strategy="paired_typo")


def test_random_smiles_is_explicit_duplicate_feature_control():
    original = frame().iloc[[0]].copy()
    result, stats, extra = augment(original, "mol", 2, mol_strategy="smiles_random")
    assert len(extra) == 2
    assert all(np.array_equal(encode_molecule(s), encode_molecule("CCO")) for s in result.canonical_smiles)
    assert stats["unique_added_pairs"] == 1


def test_candidates_matching_heldout_pair_are_rejected():
    train = frame().iloc[[0]]
    _, _, extra = augment(train, "seq", 1, seq_strategy="random", seed=99, candidate_limit=1)
    guard = LeakageGuard(extra.drop(columns="label"), "Stratified")
    _, stats, guarded = augment(train, "seq", 1, seq_strategy="random", seed=99, guard=guard, candidate_limit=1)
    assert guarded.empty and stats["heldout_pair"] == 1


def test_class_controls_match_count_and_parent_exposure():
    train = frame()
    guard = LeakageGuard(frame().iloc[:0].drop(columns="label"), "Stratified")
    sizes = []
    for cl in ("positive_only", "negative_only", "both"):
        c = Condition("seq", 1, seq_strategy="random", class_filter=cl, matched_class=True)
        a, stats, extra = materialize_training(train, c, 42, guard, config())
        b, _, duplicates = materialize_training(train, Condition(**{**c.__dict__, "duplicate_matched": True}), 42, guard, config())
        sizes.append(len(extra))
        assert list(extra.parent_row_id) == list(duplicates.parent_row_id)
        weights = balanced_sample_weights(a)
        assert weights[a.label == 0].sum() == pytest.approx(weights[a.label == 1].sum())
    assert len(set(sizes)) == 1 and sizes[0] > 0


def test_low_data_subsets_are_nested_and_both_classes_present():
    df = frame()
    small, large = stratified_subset(df, 0.05, 42), stratified_subset(df, 0.5, 42)
    assert set(small.row_id) <= set(large.row_id)
    assert set(small.label) == {0, 1}
    assert len(large) <= len(df)


def test_grouped_splits_partition_each_interaction_exactly_once():
    df = frame()
    groups = {p: np.arange(len(df)).astype(str) for p in PROTOCOLS}
    splits, stats = build_splits(df, groups, n_splits=2)
    for protocol in PROTOCOLS:
        assert sorted(np.concatenate([te for _, te in splits[protocol]])) == list(range(len(df)))
        for tr, te in splits[protocol]:
            assert not set(tr) & set(te)


@pytest.mark.parametrize("model", ["LightGBM", "TwoTowerMLP", "CNNDualEncoder", "CrossAttention"])
def test_training_api_excludes_test_labels_and_is_repeatable(model):
    df = frame()
    with pytest.raises(ValueError, match="held-out labels"):
        fit_predict(df, df, model, 42, config())
    a, _ = fit_predict(df, df.drop(columns="label"), model, 42, config())
    b, _ = fit_predict(df, df.drop(columns="label"), model, 42, config())
    np.testing.assert_array_equal(a, b)
    assert np.isfinite(a).all()


def test_metrics_reject_single_class_and_use_fixed_threshold():
    out = metrics([0, 1], [0.4, 0.6])
    assert out == {"ROC-AUC": 1.0, "PR-AUC": 1.0, "MCC": 1.0, "F1": 1.0}
    with pytest.raises(ValueError):
        metrics([1, 1], [0.4, 0.6])


def test_plan_reuses_baseline_identity_across_experiments_and_reports_all_models():
    plan = experiment_plan(list(range(1, 7)), PROTOCOLS, ["LightGBM", "TwoTowerMLP", "CNNDualEncoder", "CrossAttention"])
    baselines = [c for _, _, p, m, c in plan if c.mode == "none" and c.fraction == 1 and p == "Molecule-Disjoint" and m == "LightGBM"]
    assert len(set(baselines)) == 1
    assert not any("best" in c.name for *_, c in plan)
    assert len({m for e, _, _, m, _ in plan if e == 6}) == 4


def test_repeated_seeds_are_not_counted_as_independent_folds(tmp_path):
    rows = []
    for fold in range(3):
        for seed in range(4):
            for method, score in (("none", 0.6), ("aug", 0.6 + 0.01 * fold)):
                rows.append(dict(experiment=2, section="alignment", protocol="Stratified", model="LightGBM",
                                 fraction=1.0, fold=fold, seed=seed, method=method, n_test=20, n_real_train=80,
                                 **{k: score for k in ("ROC-AUC", "PR-AUC", "MCC", "F1")}))
    summarize(rows, tmp_path)
    summary = pd.read_csv(tmp_path / "paired_summary.csv")
    assert (summary.folds == 3).all() and (summary.seeds == 4).all()
    assert summary.mean_delta.iloc[0] == pytest.approx(0.01)


def test_single_fold_has_no_spurious_confidence_interval():
    interval = paired_interval([0.1], [0.25])
    assert interval["ci_low"] is None and interval["ci_high"] is None


def test_reports_are_byte_identical_after_sorted_json_cache_roundtrip(tmp_path):
    import json
    from src.benchmark_reporting import write_fidelity_report

    fresh, cached = tmp_path / "fresh", tmp_path / "cached"
    fresh.mkdir()
    cached.mkdir()
    rows = [dict(experiment=2, section="alignment", protocol="Stratified", model="LightGBM",
                 fraction=1.0, fold=0, seed=42, method=method, n_test=20, n_real_train=80,
                 **{k: score for k in ("ROC-AUC", "PR-AUC", "MCC", "F1")},
                 augmentation_z=2, augmentation_a=1)
            for method, score in (("none", 0.6), ("aug", 0.7))]
    summarize(rows, fresh)
    summarize(json.loads(json.dumps(rows, sort_keys=True)), cached)
    fidelity = [{"trial_id": "trial", "type": "DNA", "accepted": 3, "fidelity": 0.9}]
    write_fidelity_report(fidelity, fresh / "fidelity_summary.csv")
    write_fidelity_report(json.loads(json.dumps(fidelity, sort_keys=True)), cached / "fidelity_summary.csv")
    assert len(list(fresh.glob("*.csv"))) == 5
    for report in fresh.glob("*.csv"):
        assert report.read_bytes() == (cached / report.name).read_bytes()


def test_run_lock_rejects_concurrent_writers_and_releases_on_failure(tmp_path):
    with pytest.raises(ValueError):
        with evaluation_lock(tmp_path):
            with pytest.raises(RuntimeError, match="already locked"):
                with evaluation_lock(tmp_path):
                    pass
            raise ValueError("simulated interrupted evaluation")
    assert not (tmp_path / ".pipeline.lock").exists()


def test_molecular_augmentation_reproducible_across_hash_seeds(tmp_path):
    import os
    import subprocess
    import sys
    command = ("import json; from src.benchmark_augmentation import molecular_pool; "
               "print(json.dumps(molecular_pool('Oc1ccccc1', 'bioisostere_all')[0]))")
    outputs = []
    for seed in ("1", "789"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        result = subprocess.run([sys.executable, "-c", command], env=env, capture_output=True, text=True, check=True)
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]


def test_matched_modalities_have_identical_realized_volume():
    train = frame()
    guard = LeakageGuard(frame().iloc[:0].drop(columns="label"), "Stratified")
    counts = []
    for mode in ("seq", "mol", "dual"):
        c = Condition(mode, 1, seq_strategy="random", mol_strategy="bioisostere_all", matched_modalities=True)
        result, stats, extra = materialize_training(train, c, 2, guard, config())
        counts.append(len(extra))
        assert stats["accepted_rows"] == len(extra)
    assert len(set(counts)) == 1 and counts[0] > 0


def test_corrupt_cached_predictions_and_metrics_are_rejected(tmp_path):
    from src.benchmark import atomic_json
    from src.benchmark_data import digest, file_sha256
    cfg = {"seed": 42}
    tid = digest(cfg)
    pred_path = tmp_path / f"{tid}.predictions.csv"
    pd.DataFrame({"row_id": [0, 1], "label": [0, 1], "prediction": [0.3, 0.7]}).to_csv(pred_path, index=False)
    path = tmp_path / f"{tid}.json"
    record = {"trial_config": cfg, "trial_id": tid, "metrics": metrics([0, 1], [0.3, 0.7]),
              "artifact_hashes": {pred_path.name: file_sha256(pred_path)}}
    atomic_json(path, record)
    assert validate_cached_trial(path, cfg)["metrics"]["ROC-AUC"] == 1
    record["metrics"]["ROC-AUC"] = 0.5
    atomic_json(path, record)
    with pytest.raises(ValueError, match="metrics disagree"):
        validate_cached_trial(path, cfg)
    pred_path.write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        validate_cached_trial(path, cfg)


def test_opposing_synthetic_labels_remove_both_parent_candidates(monkeypatch):
    from collections import Counter
    import src.benchmark_augmentation as module
    train = pd.DataFrame({"row_id": [0, 1], "type": ["DNA", "DNA"],
                          "sequence": ["AAAACCCC", "TTTTCCCC"], "canonical_smiles": ["CCO", "CCO"], "label": [0, 1]})
    monkeypatch.setattr(module, "sequence_candidates", lambda *a, **k: (["GGGGCCCC"], Counter()))
    for ordered in (train, train.iloc[::-1]):
        result, stats, extra = augment(ordered, "seq", 1, seq_strategy="random", candidate_limit=1)
        assert len(result) == 2 and extra.empty
        assert stats["conflicting_synthetic_rows_removed"] == 1
        assert stats["parents_with_accepted"] == 0
