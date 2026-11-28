"""Frozen inputs for the published AptaBench interaction-level evaluation (WSL)."""
import fcntl
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from experiments import common as shared
from src.benchmark_data import file_sha256, load_dataset
WORK = shared.ROOT
OUT = WORK / "results/novelty"
REPO = WORK
PROTOCOLS = {"apt": "disjoint_aptamer.json", "mol": "disjoint_molecule.json"}
HASHES = {"AptaBench_dataset.csv": "24c25fd7b514ff9b86bf14c415abb1888071a2e91a566af498659b96f5885e44",
          "disjoint_aptamer.json": "4f6de8c318fc4e27c4da65416c255141185ff1933eea722372622c38d122b5cd",
          "disjoint_molecule.json": "2461395504ae33c67f2b7cf348b8400700ab965f37fc21f32a3a4186235e774b"}
FEATURES = ["row_id", "type", "sequence", "canonical_smiles"]
SEED = 42
LEVELS = ("far", "middle", "near")
ACTIONS = ("Baseline", "SeqAug", "MolAug", "DualAug")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)

@contextmanager
def lock():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

def inputs():
    return shared.inputs()

def frames(raw, split):
    return tuple(raw.loc[sorted(split[k])].reset_index(drop=True) for k in ("train_idx", "val_idx"))

def auc(labels, prediction):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, prediction)) if len(np.unique(labels)) == 2 else None

def prepared():
    manifest = read(OUT / "prepared.json")
    for name, checksum in manifest["files"].items():
        assert file_sha256(OUT / name) == checksum, name
    return manifest
