# Aptamer–molecule augmentation

Reproducible experiments on data augmentation, distribution shift and train-only
parent selection for aptamer–small-molecule interaction prediction.

All studies use **one entry point, `run_all.py`**. The repository contains the
experimental code, fixed configurations, published split assignments and tests.
Generated predictions, synthetic data, caches, logs, IDE settings and local
background launchers are excluded.

## Setup

The validated execution environment is Linux/WSL with Python 3.12.3.
The pinned requirements describe the environment used for the recorded runs;
they are top-level pins, not a complete transitive lock. Cross-platform or
cross-hardware bitwise identity is not assumed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The exact original `data/AptaBench_dataset.csv` is included, with source and
CC BY 4.0 attribution in [the data documentation](data/README.md). Keep its
original row order: the published JSON splits reference source row numbers.
No pretrained embeddings, separate dataset download or previous results
folders are required.

```bash
python -m pytest -q tests
python run_all.py --help
```

LightGBM studies run on CPU. CUDA is optional for the neural models, but use the
same device and environment when checking an exact training repeat.

## Experiments

| Study | What it reproduces | Full invocation |
|---|---|---|
| Benchmark 1–6 | Low-data, fold stability, fidelity, ablations, augmentation ratios/classes, model comparison | `python run_all.py --exp all --seeds 42 43 44 --device cuda` |
| Shift-aware pilot | Nested training episodes; fixed strategies, policy without shift, shift-aware policy and retrospective oracle | `python run_all.py --study shift --stage run --folds 0 1 2 3 4 --seeds 42 --device cuda` |
| Split attribution | Original/deduplicated data, published/regenerated/v2 splits, cluster and nearest-neighbour diagnostics | `python run_all.py --study split-audit --stage run` |
| Split-seed controls | Author versus v2 grouping with split seeds 42–46 and a fixed model | `python run_all.py --study split-audit --stage robustness` |
| Published-split novelty | Baseline/SeqAug/MolAug/DualAug within aptamer and molecule novelty bins | `python run_all.py --study novelty` |
| Directed parents | Ordinary/random/directed selection for SeqAug and DualAug, plus baseline | `python run_all.py --study directed --stage run` |

`--exp all` means **benchmark experiments 1–6**, not every study in this table.
Each study has `--help`, explicit fold selection and its own output directory.
For benchmark Exp2 or Exp6 alone, replace `--exp all` with `--exp 2` or `--exp 6`.
The first novelty/directed/split-audit invocation computes an exact sequence
similarity matrix from the dataset; it can take substantial time and is cached
under `results/cache/` for later invocations.

Small engineering checks, **not scientific results**:

```bash
python run_all.py --exp 6 --smoke --protocols Aptamer-Disjoint --models LightGBM --device cpu
python run_all.py --study shift --stage smoke --protocols Aptamer-Disjoint --models LightGBM --folds 0 --seeds 42 --device cpu
python run_all.py --study split-audit --stage plan
python run_all.py --study novelty --smoke --protocols apt mol --folds 0
python run_all.py --study directed --stage smoke --folds 0 3 --seeds 42
```

Full-budget generation can be expensive. A directed single-block run is
`python run_all.py --study directed --stage run --folds 0 --seeds 42`.
The complete directed study has 5 folds × 3 seeds × 7 arms = 105 fits.

## Original AptaBench baseline follow-up

The separate `--study aptabench-reproduction` mode restores the author's
OneHot/MorganFP feature functions, saved per-protocol LightGBM parameters,
train-only scaling and unweighted fitting on the original published splits.
Run `--stage preflight` to audit inputs, `--stage smoke --folds 0` for a small
engineering check, or `--stage run` for all 15 baseline fits. See
[the replication protocol](docs/aptabench_reproduction.md) for commands,
reference values, environment differences and limits of historical replication.
This follow-up does not change the existing benchmark v2 or its recorded results.

## Protocol boundaries

These studies are **different evaluation settings**, not interchangeable tables:

- **Benchmark v2 and shift pilot:** deduplicated data, rebuilt v2 splits;
  generated candidates are screened against held-out **features**, never labels.
  The pilot also uses target features to measure shift. These are not entirely
  inductive generators that never inspect target covariates.
- **Novelty study:** original observations and published AptaBench splits;
  candidate filtering uses held-out features. Novelty bins describe the
  distance from the original training objects.
- **Directed-parent study:** original observations and published
  Aptamer-Disjoint splits; parent scoring, generation and selection use **train
  only**. Test features enter prediction and a post-selection collision audit.

Changing the split definition changes the generalization question. A higher
v2 baseline is not evidence that augmentation or the model improved.
Repeated measurements with different pKd values are not automatically data
errors; deduplication changes the unit of observation for the binary model.

The directed study uses a fixed class-matched budget: half the smaller accepted
SeqAug/DualAug pool in each class. Ordinary sampling is uniform over candidate
interaction pairs; random-parent sampling is uniform over active parent
sequences; directed sampling weights those sequences by their train-only
isolation rank. The random control is essential for attributing any benefit to
isolation rather than simply reweighting frequently observed aptamers.

## Recorded findings and reproduction status

The original full v2 runs covered **Exp2 and Exp6**, five folds and three seeds.
Code for all six benchmark experiments is included; Exp1/3/4/5 are not presented
as completed full-budget v2 series. Subsequent completed studies include the
shift pilot, split attribution/robustness, published-split novelty and directed
parent selection. See [experiment definitions](docs/experiments.md) and
[recorded results](docs/results.md).

On distant aptamers, directed DualAug reached mean ROC-AUC **0.6791**, versus
**0.6626** for ordinary DualAug and **0.6624** for random-parent DualAug.
Directed SeqAug (**0.6701**) did not exceed random-parent SeqAug (**0.6792**).
Only three published folds contain the far group. Seeds are averaged within
folds and do not count as independent test datasets. These results do not
establish a universal or statistically significant method advantage.

## Outputs and repeatability

The benchmark writes `results_v2/<run-id>/`; other studies write under
`results/`. Output paths are configurable with `--output-dir`. Numerical
artifacts, selected parents, predictions and runtime/source identities are
saved. Reusing an output directory requires the same declared identity;
completed artifacts are validated before reuse. Use a **new output directory**
for an independent repeat, and keep the same seed, device and dependencies.
Do not edit computational sources while a run is active.

The scientific kernels were retained during repository consolidation. Recorded
historical results are not relabelled as results of a new all-study run.
Package/entry-point integration checks and small numerical comparisons are
separate from a fresh full-budget replication.

## Layout

```text
run_all.py              single public command
src/                    data, augmentation, models and benchmark 1–6
experiments/            shift, split attribution, novelty and directed studies
configs/                fixed numerical settings
data/                   published and frozen regenerated splits; data instructions
tests/                  scientific and pipeline invariants
docs/                   protocol details and recorded findings
licenses/               attribution for the vendored AptaBench split generator
```

## Protein augmentation component (preparation)

`src/protein_augmentation.py` implements deterministic random and BLOSUM62-restricted
amino-acid substitutions, protected positions and bounded filtering.
In `configs/protein_augmentation.json`, use `methods` for fixed counts or
`percentage_methods` for percentages of full sequence length
(`mutation_percent: 1.0` means 1%). The NCBI matrix is pinned locally.
See [methods, literature and dataset integration plan](docs/protein_augmentation.md).
This is a tested component, not an end-to-end protein benchmark: dataset adapters,
task/label definitions, representations and configurable multi-dataset execution
are pending the dataset list. Existing experiment kernels are unchanged.

The unvalidated historical DTI/protein scaffolding and individual per-experiment
launcher scripts are not part of this submission. Their prior versions remain
in Git history. AptaBench's split generator is retained under its MIT license;
see [data provenance](data/README.md) and [the notice](licenses/AptaBench-MIT.txt).
