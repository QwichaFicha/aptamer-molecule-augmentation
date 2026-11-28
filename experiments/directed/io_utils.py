"""Input validation and atomic artifacts shared by the directed experiment."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sys

from experiments import common as previous
from src.benchmark_data import file_sha256
WORK = previous.ROOT
HERE = Path(__file__).resolve().parent
ROOT = WORK / "results/directed"
FEATURES = previous.FEATURES
read, save = previous.read, previous.save
SEEDS = (42, 43, 44)
MODES = ("SeqAug", "DualAug")
POLICIES = ("ordinary", "random", "directed")
ARMS = ("Baseline",) + tuple(f"{policy}_{mode}" for mode in MODES for policy in POLICIES)


def csv_save(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)
    return file_sha256(path)


def frame_hash(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def committed(folder, record):
    if not record.exists():
        return None
    info = read(record)
    for name, checksum in info["files"].items():
        if Path(name).name != name or file_sha256(folder/name) != checksum:
            raise ValueError(f"Corrupt artifact {folder/name}")
    return info


@contextmanager
def lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root/".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def configuration():
    raw, splits, config = previous.inputs()
    config = dict(config, split_policy="published_JSON", heldout_use="prediction_and_post_selection_audit_only")
    return raw, splits["apt"], config


def identity(root):
    # Numerical algorithms, runner and evaluation code are frozen once a run starts.
    code = {p.name: file_sha256(p) for p in (HERE/n for n in
            ("core.py", "io_utils.py", "runner.py", "evaluate.py"))}
    value = {
        "version": 1, "code": code,
        "input_hashes": previous.HASHES,
        "runtime": previous.provenance(), "config": previous.configuration(),
        "previous_loader_sha256": file_sha256(Path(previous.__file__)),
        "seeds": list(SEEDS), "folds": list(range(5)),
        "isolation": "1-max SequenceMatcher(train_query,other_distinct_train); raw sequence strings",
        "weights": "1+4*(average_rank(isolation)-1)/(number_of_unique_train_sequences-1)",
        "budget": "per class floor(0.5 * min(SeqAug candidates,DualAug candidates)); equal for all 6 arms",
        "far_upper_exclusive": 0.6742001070090957,
        "near_lower_inclusive": 0.7391304347826086,
        "primary": "far ROC-AUC gain vs same-fold same-seed baseline; directed-minus-ordinary and directed-minus-random",
        "test_use": "after training-only selection is committed, prediction and posthoc collision audit",
    }
    path = root/"protocol.json"
    if path.exists() and read(path) != value:
        raise ValueError("Run protocol changed. Keep previous artifacts and use a separate output directory.")
    if not path.exists():
        save(path, value)
    return value
