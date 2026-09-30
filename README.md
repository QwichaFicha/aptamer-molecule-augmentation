# Systematic Evaluation of Data Augmentation for Aptamer–Small-Molecule Interaction Prediction

This repository contains the anonymous, standalone implementation for benchmarking sequence-side, molecule-side, and dual-modality data augmentation for predicting aptamer–small-molecule interactions.

---

## Repository Structure

```text
aptamer-molecule-augmentation/
├── data/                         # Benchmark dataset and evaluation splits
│   ├── AptaBench_dataset.csv
│   ├── stratified.json
│   ├── disjoint_aptamer.json
│   └── disjoint_molecule.json
├── src/                          # Modular core package
│   ├── __init__.py
│   ├── encoders.py               # Feature extractors (OneHot, Kmer-4, Morgan, ChemBERTa, etc.)
│   ├── augmenters.py             # Biophysical RNA mutators and RDKit bioisosteric engines
│   ├── models.py                 # Downstream architectures (LightGBM, TwoTower, CNN, CrossAttn)
│   └── trainers.py               # Training and evaluation routines with Early Stopping
├── scripts/                      # Standalone experiment modules
│   ├── exp1_low_data.py          # Exp 1: Low-Data Benchmark (5% to 100%)
│   ├── exp2_fold_stability.py    # Exp 2: Per-Fold Stability Analysis (Folds 0–4)
│   ├── exp3_fidelity.py          # Exp 3: Biophysical & Chemical Fidelity Filtering
│   ├── exp4_ablation.py          # Exp 4: Structure & Chemistry-Breaking Ablation
│   ├── exp5_dual_ratio.py        # Exp 5: DualAug, Class-Selectivity, and Ratio Screening
│   ├── exp6_model_pool.py        # Exp 6: Multi-Architecture Model Pool Comparison
│   ├── exp7_shift_aware.py       # Exp 7: Shift-aware adaptive augmentation with detailed logs
│   ├── exp8_dti_generalization.py # Exp 8: Davis DTI generalization (stratified/target/drug protocols)
│   └── exp9_sequence_protein_extension.py # Extension point for RNA/peptide–protein systems
├── run_all.py                    # Master benchmark runner (CLI)
├── requirements.txt              # Pip dependencies
└── README.md
```

## Environment Setup
### System Requirements
- OS: Linux, macOS, or Windows via WSL2 (Ubuntu 20.04+).
- Python: 3.10+ (Recommended).
- GPU: CUDA-enabled GPU (Nvidia T4/P100/V100/A100 or RTX series) recommended for deep learning experiments.
### Standard Setup via Virtual Environment

```Bash
# 1. Create and activate a clean Python environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

## Data Preparation
Ensure the following 4 files are placed inside the data/ directory:

1. `data/AptaBench_dataset.csv` — Full interaction dataset.
2. `data/stratified.json` — 5-Fold in-distribution splits.
3. `data/disjoint_aptamer.json` — 5-Fold unseen aptamer sequence splits.
4. `data/disjoint_molecule.json` — 5-Fold unseen ligand scaffold splits.

## Reproducing Benchmark Experiments
You can reproduce any individual experiment or run the entire suite using `run_all.py`.
### 1. Run the Entire Legacy Benchmark Suite
To execute experiments 1-6 sequentially across all protocols:

```Bash
python run_all.py --exp all
```
### 2. Run Specific Experiments
#### Experiment 1: Low-Data Benchmark (5%, 10%, 25%, 50%, 100%)
Evaluates scaling behavior under experimental data scarcity across all 3 splits:

```Bash
python run_all.py --exp 1
```

Output files: `results_exp1_Stratified.csv`, `results_exp1_Aptamer-Disjoint.csv`, `results_exp1_Molecule-Disjoint.csv`

#### Experiment 2: Per-Fold Stability Analysis
Outputs granular fold-by-fold results (Folds 0–4) across all protocols:

```Bash
python run_all.py --exp 2
```

Output files: `results_exp2_Stratified.csv`, `results_exp2_Aptamer-Disjoint.csv`, `results_exp2_Molecule-Disjoint.csv`

#### Experiment 3: Biophysical and Chemical Fidelity Filtering
Compares unconstrained mutations against structural/physicochemical fidelity filtering:

```Bash
python run_all.py --exp 3
```
Output file: `results_exp3_fidelity.csv`

#### Experiment 4: Structure-Breaking and Chemistry-Breaking Ablation
Evaluates biophysical/chemical profiles and downstream destruction tests:

```Bash
python run_all.py --exp 4
```

Output files: `results_exp4_biophysics.csv`, `results_exp4_downstream_ml.csv`

#### Experiment 5: DualAug, Class Selectivity, and Augmentation Ratio

Tests joint multimodal mutations, positive/negative class selectivity, and ratios (×1, ×2, ×4):

```Bash
python run_all.py --exp 5
```

Output files: `results_exp5_dual_synergy.csv`, `results_exp5_class_selectivity.csv`

#### Experiment 6: Multi-Architecture Model Pool Comparison
Benchmarks LightGBM, TwoTowerMLP, CNNDualEncoder, and CrossAttention across 7 configurations:

```Bash
python run_all.py --exp 6
```

Output files: `results_exp6_model_pool_Aptamer-Disjoint.csv`, `results_exp6_model_pool_Molecule-Disjoint.csv`

#### Experiment 7: Shift-aware Adaptive Augmentation
Runs robust multi-kNN shift detection + adaptive policy and logs per-fold decisions.

```Bash
python run_all.py --exp 7
```

Output files:
- `results_exp7_shift_aware.csv`
- `results_exp7_shift_aware_summary.csv`
- `results_exp7_policy_decisions.csv`

#### Experiment 8: Davis DTI Generalization
Requires a user-provided Davis CSV and does **not** download data automatically.

```Bash
python run_all.py --exp 8 --davis-dataset davis_dataset.csv --seed 42
```

Expected columns:
- required: `protein_sequence` (or `target_sequence`), `canonical_smiles`, `label`
- optional grouping columns: `target_id`, `drug_id`

Output files:
- `results_exp8_dti_generalization.csv`
- `results_exp8_dti_generalization_summary.csv`
- `results_exp8_policy_decisions.csv`

#### Experiment 9: RNA/Peptide–Protein Extension Entry Point
Reusable adapter for third systems with explicit schema/protocol checks.

```Bash
python run_all.py --exp 9 --sequence-protein-dataset path/to/rna_or_peptide_protein.csv --exp9-protocol Stratified --seed 42
```

Expected columns:
- `sequence` (RNA or peptide sequence)
- `protein_sequence`
- `label` (binary)

---

## Shift Detection Methodology (Old vs Robust)

### Legacy absolute score (compatibility mode)
- Score: mean 1-NN cosine distance from test to train.
- This is still available through `score_mode=\"legacy_1nn_absolute\"` for reproducibility.

### Robust default score
- Compute kNN distances for `k in {1,3,5}` (configurable).
- Build reference from train-to-train distances (self-neighbors excluded).
- Relative score per k:
  - `(test_to_train - train_to_train) / max(train_to_train, eps)`
- Aggregate robustly (median by default) across points and k.

### Policy decision process
- Per modality thresholds: low/high.
- Weak evidence (< low): no augmentation.
- Moderate: low budget (default ×1).
- Strong: high budget (default ×4).
- If two modalities have comparable strong evidence, choose `dual`; otherwise pick strongest modality.

### Decision logging
`results_exp7_policy_decisions.csv` and `results_exp8_policy_decisions.csv` include protocol/fold, unique counts, per-k diagnostics, relative/absolute scores, thresholds, selected mode/budget, and reason.

### Runner scope note
`python run_all.py --exp all` intentionally remains the legacy Exp1-6 suite and does not implicitly run Exp7/Exp8/Exp9.

### Limitation note
Detector correctness and augmentation effectiveness are different quantities: correctly identifying shift direction does not guarantee that a chosen augmentation budget will improve downstream metrics.