import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_exp8_module_with_stubs(monkeypatch):
    fake_lgb = types.ModuleType("lightgbm")

    class _DummyLGBMClassifier:  # pragma: no cover
        pass

    fake_lgb.LGBMClassifier = _DummyLGBMClassifier
    monkeypatch.setitem(sys.modules, "lightgbm", fake_lgb)

    fake_rdkit = types.ModuleType("rdkit")
    fake_rdkit.Chem = types.SimpleNamespace()
    fake_rdkit.rdBase = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "rdkit", fake_rdkit)

    fake_encoders = types.ModuleType("src.encoders")
    fake_encoders.get_morgan_fp = lambda smiles: [0.0]
    fake_encoders.protein_conjoint_triad = lambda seqs: [[0.0] for _ in seqs]
    monkeypatch.setitem(sys.modules, "src.encoders", fake_encoders)

    fake_protein_augmenters = types.ModuleType("src.protein_augmenters")
    fake_protein_augmenters.conservative_protein_mutants = lambda sequence, count, seed: []
    monkeypatch.setitem(sys.modules, "src.protein_augmenters", fake_protein_augmenters)

    module_path = REPO_ROOT / "scripts" / "exp8_dti_generalization.py"
    spec = importlib.util.spec_from_file_location("exp8_schema_test_module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exp8_normalizes_target_sequence_to_protein_sequence(monkeypatch):
    exp8 = _load_exp8_module_with_stubs(monkeypatch)
    df = pd.DataFrame(
        {
            "target_sequence": ["MKT"],
            "canonical_smiles": ["CCO"],
            "label": [1],
        }
    )

    normalized = exp8._normalize_davis_columns(df)
    exp8._validate_columns(normalized)

    assert "protein_sequence" in normalized.columns
    assert normalized["protein_sequence"].tolist() == ["MKT"]
