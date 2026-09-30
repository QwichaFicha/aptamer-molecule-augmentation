import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ALL = REPO_ROOT / "run_all.py"


def _run_run_all(*args, cwd=None):
    return subprocess.run(
        [sys.executable, str(RUN_ALL), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
    )


def test_help_exposes_exp8_exp9_cli_options():
    result = _run_run_all("--help")
    assert result.returncode == 0
    assert "--davis-dataset" in result.stdout
    assert "--sequence-protein-dataset" in result.stdout
    assert "--exp9-protocol" in result.stdout
    assert "8" in result.stdout and "9" in result.stdout


def test_exp9_requires_sequence_protein_dataset_argument():
    result = _run_run_all("--exp", "9")
    assert result.returncode != 0
    assert "requires --sequence-protein-dataset PATH" in result.stderr
    assert "rna_or_peptide_protein.csv" in result.stderr


def test_importing_run_all_does_not_require_datasets_or_start_work(tmp_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}"
    result = subprocess.run(
        [sys.executable, "-c", "import run_all; print('import-ok')"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "import-ok" in result.stdout
    assert "Executing Benchmark on Device" not in result.stdout
