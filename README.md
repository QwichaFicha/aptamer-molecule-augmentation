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
│   └── exp6_model_pool.py        # Exp 6: Multi-Architecture Model Pool Comparison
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

# 3. (Optional) Install external representation models
pip install git+https://github.com/ml-jku/clamp.git
pip install unimol_tools
```

## Data Preparation
Ensure the following 4 files are placed inside the data/ directory:

1. `data/AptaBench_dataset.csv` — Full interaction dataset.
2. `data/stratified.json` — 5-Fold in-distribution splits.
3. `data/disjoint_aptamer.json` — 5-Fold unseen aptamer sequence splits.
4. `data/disjoint_molecule.json` — 5-Fold unseen ligand scaffold splits.

## Reproducing Benchmark Experiments
You can reproduce any individual experiment or run the entire suite using `run_all.py`.
### 1. Run the Entire Benchmark Suite
To execute all 6 experiments sequentially across all protocols:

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