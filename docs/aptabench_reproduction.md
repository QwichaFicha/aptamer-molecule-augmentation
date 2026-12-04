# Original AptaBench baseline replay (local follow-up)

This study addresses the first follow-up request: replay the released
OneHot + MorganFP LightGBM baseline on all three **published** split files.
It is separate from the existing v2 benchmark and does not change its encoders,
weights, model settings or recorded results.

## Exact procedure

- Keep all 6,289 original rows, their order and source strings. No deduplication,
  molecule re-canonicalization, rebuilding splits or augmentation.
- Use the original `infer_types_from_sequences`, `onehot_with_type_bit` and
  `morgan_fp` function bodies from the downloaded AptaBench-C48A archive.
  They are extracted into `src/author_features.py` to avoid the archive modules'
  unrelated pretrained-model downloads. Their AST hashes are checked at runtime.
- OneHot: four position-major channels for 216 positions plus one type bit,
  **865 features**. Type is inferred from presence of U, not the dataset `type`
  column. U becomes T; non-ACGT characters are removed before truncation. These
  historical conventions are preserved for replication, not recommended as fixes.
- Morgan: radius 2, 1,024 binary bits, direct parsing of source SMILES. Original
  invalid-SMILES zero-vector behavior is preserved and counted in the audit.
- Concatenate as float32: **1,889 features**. Fit `StandardScaler` on each train
  fold and transform its held-out fold; never fit the scaler on held-out rows.
- Restore the per-protocol saved `best_params` from the archived result CSVs.
  The config records source hashes, exact floats and reference ROC-AUC/MCC.
  Model seed 42, two CPU threads, no class/sample weights, no early stopping.
  Other LightGBM defaults remain unchanged, including `subsample_freq=0`:
  do not activate bagging merely because the saved `subsample` is below one.
- Use `predict_proba` for ROC-AUC and `predict` for MCC as in the author code.
  Aggregate five fold scores with population standard deviation (`ddof=0`).
  AP and F1 are additional diagnostics, not archived comparison targets.

| Published protocol | Trees | Leaves | Learning rate | L2 | Archived mean ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Stratified | 495 | 39 | 0.0385263 | 0.161827 | 0.949063 |
| Aptamer-Disjoint | 278 | 127 | 0.0511324 | 0.00280117 | 0.842860 |
| Molecule-Disjoint | 244 | 103 | 0.120816 | 0.0319164 | 0.885833 |

Full precision, depth and column/subsample settings are in
`configs/aptabench_reproduction.json`.

## Commands (Linux/WSL, existing project environment)

```bash
python run_all.py --study aptabench-reproduction --stage preflight
python run_all.py --study aptabench-reproduction --stage smoke --folds 0
python run_all.py --study aptabench-reproduction --stage run
```

The last command performs **15 baseline fits**, not the augmentation study or a
new Optuna search. It uses CPU even when CUDA is available. No sequence-similarity
matrix is needed. To run one complete block first:

```bash
python run_all.py --study aptabench-reproduction --stage run --protocols Aptamer-Disjoint --folds 0
```

Then invoke the full command to reuse that block after hash and metric checks.
Ctrl+C releases the output lock; repeating the same command reuses verified
completed fits. An interrupted unfinished fit is trained again. If code,
settings or package versions change, choose a new output directory.

The smoke stage uses at most 48 rows per class on each side of a fold and eight
trees. It is saved separately and cannot establish scientific replication.
Preflight encodes/audits all input rows but trains nothing.

## Outputs

Default full/preflight output: `results/aptabench_reproduction/`; smoke output:
`results/aptabench_reproduction_smoke/`. Override with `--output-dir`.

- `manifest.json`: configuration, code/input hashes, environment and differences
  from the archive's declared package versions.
- `input_audit.json`: feature hashes, unique feature counts before augmentation,
  historical filtering/truncation/type behavior, dominant negative source.
- `source_class_counts.csv`, `fold_class_balance.csv`: provenance/class audit.
- `<protocol>/foldN/`: row-level probabilities and hard predictions, metrics,
  effective estimator parameters, scaler hashes and completion checksum record.
- `comparison.csv`: computed means/stds and archived targets. Differences are
  populated only for full five-fold non-smoke protocol runs.
- `status.json`: requested-block completion versus all-15-fit completion.

## Interpretation and remaining work

Matching inputs and methods does not guarantee matching historical numbers.
The archive uses different declared Python/NumPy/sklearn/RDKit versions from our
current environment. It does not include the cached feature matrices or per-fold
predictions that produced the historical CSVs. The archive's declaration alone
does not prove those exact versions produced every historical result. Report
remaining discrepancies and investigate them; do not tune settings to the target.

The author screening selected hyperparameters on the same five folds used for
the reported final evaluation. This replay preserves that historical procedure
using saved settings; its scores are not a new unbiased assessment after tuning.

This stage does **not** yet complete the remaining feedback: complexity/weighting
controls, neural encoder/masking and convergence changes, synthetic-feature
coverage, source-mixture subsets and single-modality baselines. Those should
follow the baseline audit with predeclared train-only rules. In particular,
feature uniqueness before augmentation is not evidence of expanded coverage.

## Completed discrepancy diagnosis — 3 December 2026

All 15 full-budget baseline fits completed. The three local published split
files are byte-identical to the downloaded archive. Parsed dataset values,
source row order, saved parameters and per-protocol/combined reference tables
also agree. The reference values below are archive CSV values, not independently
verified historical training outputs.

| Protocol | Archived ROC-AUC | Replayed ROC-AUC | Difference |
|---|---:|---:|---:|
| Stratified | 0.949063 | 0.945215 | -0.003849 |
| Aptamer-Disjoint | 0.842860 | 0.694332 | -0.148529 |
| Molecule-Disjoint | 0.885833 | 0.847800 | -0.038033 |

To rule out the ported training procedure, `experiments/aptabench_diagnostics.py`
executes the original final evaluation loop extracted from the archive's
`screen_lgbm_optuna` function. Only a post-evaluation observation hook is appended.
Feature functions and source hashes are checked; no Optuna search is rerun.

Three complete 15-fit controls used the same fixed parameters and published rows:

1. Current WSL/Python 3.12.3 environment: all 15 prediction CSVs were byte-identical
   to the baseline replay.
2. WSL/Python 3.12.3 with NumPy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn
   1.7.2, LightGBM 3.3.5 and RDKit 2025.9.6: all 15 prediction CSVs were again
   byte-identical. The main project environment was not changed.
3. Windows/Python 3.10.4 with those same declared package versions: all features,
   scaler statistics, hard predictions and protocol ROC-AUC means matched.
   Four prediction CSVs were byte-identical; other probability differences were
   at most 2.22e-16. This is numerical agreement, not bitwise cross-platform identity.

A separate five-fit control changed only the Aptamer-Disjoint partition to the
previously frozen raw-data author-generator output. Its mean ROC-AUC was
**0.821419**, versus **0.694332** on published assignments (+0.127087). This shows
large split sensitivity with identical features and model settings. It does NOT
reproduce the archived 0.842860 or establish which partition produced that table.
The regenerated scores must not replace the published-split baseline.

Therefore the tested implementation/environment differences do not explain the
historical discrepancy. Remaining unknowns include the exact historical feature
cache, row ordering, split version and execution state that produced the archived
CSV. Resolving these requires the corresponding author artifacts: feature arrays
with row IDs/hashes, exact split hashes, per-fold predictions or model dumps,
training configuration and package/source manifest. Do not select another split,
seed or hyperparameter setting simply because its AUC is nearer the target.

Diagnostic numerical artifacts and version manifests are stored locally under
`results/aptabench_diagnostics/`; `verification.json` records the comparisons.
The original full replay is preserved under `results/aptabench_reproduction/`.
The study-level `independent_repeat_verified` field of that original run is not
retroactively edited; the separate diagnosis records the independently trained
controls and their agreement.

### Repeating the direct-author control

From the project root in the selected environment, use a fresh output directory:

```bash
python -m experiments.aptabench_diagnostics --author-archive /path/to/AptaBench-C48A --output-dir results/aptabench_diagnostics/new_author_loop
```

The frozen partition control uses:

```bash
python -m experiments.aptabench_diagnostics --author-archive /path/to/AptaBench-C48A --output-dir results/aptabench_diagnostics/new_regenerated_control --protocols Aptamer-Disjoint --split-source regenerated-aptamer
```

Both commands use saved settings, full folds and no augmentation. They reject
existing output directories to keep independent runs separate. For version
controls, invoke the same module using the isolated interpreter. No environment
migration is necessary for further work: subsequent complexity/weighting studies
can use the verified local baseline and explicitly identify it as a replay on
published assignments whose historical reference score remains unreproduced.
