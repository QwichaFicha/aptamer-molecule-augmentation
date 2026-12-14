import json
import os
from pathlib import Path
import random
import subprocess
import sys
from dataclasses import replace

import pytest

from src.protein_augmentation import (AMINO_ACIDS, ProteinAugmentation,
    blosum62, normalize_protein, protein_candidates, protein_fidelity)


PARENT = AMINO_ACIDS * 3


def test_matrix_reference_values_and_symmetry():
    matrix = blosum62()
    assert len(matrix) == 400
    assert matrix['W', 'W'] == 11 and matrix['I', 'V'] == 3
    assert matrix['D', 'E'] == 2 and matrix['C', 'W'] == -2
    assert all(matrix[a, b] == matrix[b, a] for a, b in matrix)
    with pytest.raises(TypeError):
        matrix['A', 'A'] = 0


@pytest.mark.parametrize('strategy', ['protein_random', 'protein_blosum62'])
def test_exact_budget_filters_protection_and_reproducibility(strategy):
    cfg = ProteinAugmentation(strategy=strategy, protected_residues='C', min_identity=.96)
    before = random.getstate()
    a, stats = protein_candidates(PARENT, cfg, seed=42, count=20, protected_positions=[0, 5])
    b, other = protein_candidates(PARENT, cfg, seed=42, count=20, protected_positions=[5, 0, 5])
    assert a == b and stats == other and random.getstate() == before
    assert len(a) == len({r['sequence'] for r in a}) == 20
    assert protein_candidates(PARENT, cfg, seed=43, count=20)[0] != a
    for row in a:
        assert len(row['sequence']) == len(PARENT) and row['hamming'] == 2
        assert row['identity'] >= .96 and set(row['sequence']) <= set(AMINO_ACIDS)
        changed = [i for i, (x, y) in enumerate(zip(PARENT, row['sequence'])) if x != y]
        assert row['changed_positions'] == changed
        assert set(changed).isdisjoint({0, 5})
        assert not any(PARENT[i] == 'C' for i in changed)
        if strategy == 'protein_blosum62':
            assert min(row['substitution_scores']) >= 0


def test_random_is_not_silently_conservative():
    out, _ = protein_candidates(PARENT, ProteinAugmentation(strategy='protein_random'), count=40)
    assert any(min(row['substitution_scores']) < 0 for row in out)


def test_no_fallback_when_conservative_substitutions_impossible():
    out, stats = protein_candidates('P'*40)
    assert out == [] and stats['attempts'] == 0
    assert stats['reason'] == 'insufficient_eligible_positions'
    assert stats['unfilled'] == stats['requested']


def test_no_silent_budget_reduction_for_short_sequences():
    out, stats = protein_candidates('ARND')
    assert not out and stats['reason'] == 'mutation_budget_exceeds_identity_cap'
    out, stats = protein_candidates('ARND', ProteinAugmentation(n_substitutions=1, min_identity=.75))
    assert out and all(r['hamming'] == 1 for r in out)


def test_bounded_generation_without_duplicate_padding():
    cfg = ProteinAugmentation(n_substitutions=1, min_identity=0, max_attempts=12)
    out, stats = protein_candidates('C', cfg, count=5)
    assert [r['sequence'] for r in out] == ['A']
    assert stats['unfilled'] == 4 and stats['attempts'] == 12
    assert stats['reason'] == 'attempt_limit_reached'


def test_optional_score_filter_and_weighted_sampling():
    cfg = ProteinAugmentation(strategy='protein_random', min_total_substitution_score=22)
    out, stats = protein_candidates(PARENT, cfg)
    assert not out and stats['filter_rejections'] > 0
    cfg = ProteinAugmentation(sampling='score_weighted', min_blosum_score=1)
    out, _ = protein_candidates(PARENT, cfg)
    assert out and all(min(r['substitution_scores']) >= 1 for r in out)


def test_unknown_x_is_frozen_and_nonstandard_residues_are_not_recoded():
    cfg = ProteinAugmentation(allow_unknown_x=True)
    sequence = 'X' + PARENT
    out, _ = protein_candidates(sequence, cfg)
    assert out and all(r['sequence'][0] == 'X' for r in out)
    assert normalize_protein(' acde ') == 'ACDE'
    for sequence in ['', 'AC DU', 'ACDU', 'ACD*', 'ACDX', 'ACDB', 'ACD-']:
        with pytest.raises(ValueError):
            normalize_protein(sequence)
    with pytest.raises(ValueError):
        protein_fidelity('AX', 'AA', allow_unknown_x=True)
    with pytest.raises(ValueError):
        protein_fidelity('ACDE', 'ACD')


@pytest.mark.parametrize('params', [
    {'n_substitutions': True}, {'n_substitutions': 0}, {'n_substitutions': 1.5},
    {'min_identity': float('nan')}, {'min_identity': 1.1}, {'max_attempts': 0},
    {'min_blosum_score': -1}, {'protected_residues': 'U'}, {'allow_unknown_x': 1},
    {'sampling': 'unknown'}, {'strategy': 'protein_random', 'sampling': 'score_weighted'},
])
def test_invalid_configuration_fails(params):
    with pytest.raises(ValueError):
        ProteinAugmentation(**params)


@pytest.mark.parametrize('positions', [[-1], [60], [True], [1.0]])
def test_invalid_protected_positions_fail(positions):
    with pytest.raises(ValueError):
        protein_candidates(PARENT, protected_positions=positions)


def test_all_protected_and_zero_request():
    out, stats = protein_candidates(PARENT, protected_positions=range(len(PARENT)))
    assert not out and stats['reason'] == 'insufficient_eligible_positions'
    out, stats = protein_candidates(PARENT, count=0)
    assert not out and stats['unfilled'] == 0 and stats['attempts'] == 0


def test_presets_and_count_prefix():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root/'configs/protein_augmentation.json').read_text())
    for cfg in data['methods'].values():
        short, _ = protein_candidates(PARENT, cfg, count=3)
        full, _ = protein_candidates(PARENT, cfg, count=10)
        assert len(full) == 10 and short == full[:3]
    with pytest.raises(TypeError):
        protein_candidates(PARENT, {'typo_parameter': 1})


def test_filters_and_attempt_limits_do_not_rerandomize_proposals():
    cfg = ProteinAugmentation(strategy='protein_random', max_attempts=20)
    proposals, _ = protein_candidates(PARENT, cfg, count=100)
    filtered, _ = protein_candidates(PARENT, replace(cfg, min_total_substitution_score=0), count=100)
    assert filtered == [r for r in proposals if r['total_substitution_score'] >= 0]
    short, _ = protein_candidates(PARENT, replace(cfg, max_attempts=3), count=100)
    assert short == proposals[:len(short)]
    assert protein_candidates(PARENT, replace(cfg, min_identity=.5), count=100)[0] == proposals


def test_independent_processes_ignore_pythonhashseed():
    root = Path(__file__).resolve().parents[1]
    code = ('import json; from src.protein_augmentation import protein_candidates; '
            f'print(json.dumps(protein_candidates({PARENT!r}, seed=42), sort_keys=True))')
    a = subprocess.check_output([sys.executable, '-c', code], cwd=root,
                                env=dict(os.environ, PYTHONHASHSEED='1'))
    b = subprocess.check_output([sys.executable, '-c', code], cwd=root,
                                env=dict(os.environ, PYTHONHASHSEED='789'))
    assert a == b


@pytest.mark.parametrize("percent,length,expected", [
    (1, 244, 2), (1, 632, 6), (1, 2549, 25),
    (1, 250, 3), (0.29, 5000, 15), (0.01, 60, 1), (100, 4, 4),
])
def test_percent_rounding(percent, length, expected):
    assert ProteinAugmentation(mutation_percent=percent).substitutions_for_length(length) == expected


@pytest.mark.parametrize("percent", [0, -1, 101, True, "1", float("inf"), float("nan")])
def test_invalid_percent(percent):
    with pytest.raises(ValueError, match="mutation_percent"):
        ProteinAugmentation(mutation_percent=percent)


def test_budget_modes_are_exclusive():
    with pytest.raises(ValueError, match="either"):
        protein_candidates(PARENT, {"mutation_percent": 1, "n_substitutions": 2})
    assert ProteinAugmentation().n_substitutions == 2


@pytest.mark.parametrize("name", ["protein_random", "protein_blosum62"])
def test_percent_presets_use_whole_length_and_preserve_fixed_proposals(name):
    root = Path(__file__).resolve().parents[1]
    presets = json.loads((root / "configs/protein_augmentation.json").read_text())
    cfg = dict(presets["percentage_methods"][name], allow_unknown_x=True)
    parent = "X" * 10 + AMINO_ACIDS * 12
    protected = range(10, 110)
    variants, stats = protein_candidates(parent, cfg, count=4, protected_positions=protected)
    assert stats["sequence_length"] == 250 and stats["resolved_percent"] == 1.2
    assert stats["resolved_substitutions"] == 3 and stats["config"]["mutation_percent"] == 1
    assert len(variants) == 4
    for row in variants:
        assert row["sequence"][:110] == parent[:110]
        assert row["hamming"] == 3
        assert row["identity"] == 247 / 250
        if name == "protein_blosum62":
            assert row["min_substitution_score"] >= 0
    fixed = dict(presets["methods"][name], n_substitutions=3, allow_unknown_x=True)
    assert variants == protein_candidates(parent, fixed, count=4, protected_positions=protected)[0]


def test_percent_keeps_hard_constraints_after_rounding():
    cfg = ProteinAugmentation(mutation_percent=5)
    rows, stats = protein_candidates("A" * 50, cfg)
    assert not rows and stats["resolved_substitutions"] == 3
    assert stats["reason"] == "mutation_budget_exceeds_identity_cap"
    rows, stats = protein_candidates("A" * 60, cfg, protected_positions=range(58))
    assert not rows and stats["reason"] == "insufficient_eligible_positions"
    rows, stats = protein_candidates("A" * 60, cfg, count=2)
    assert len(rows) == 2 and all(r["identity"] == .95 for r in rows)
