import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.encoders import get_morgan_fp, protein_conjoint_triad
from src.protein_augmenters import conservative_protein_mutants
from src.shift_detection import (
    ShiftAwareAugmentationPolicy,
    ShiftPolicyConfig,
    ShiftScoreConfig,
    compute_shift_report,
    decision_row_from_reports,
)


def _normalize_davis_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    if "protein_sequence" not in normalized.columns and "target_sequence" in normalized.columns:
        normalized["protein_sequence"] = normalized["target_sequence"]
    return normalized


def _validate_columns(df: pd.DataFrame):
    required = ["protein_sequence", "canonical_smiles", "label"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required Davis columns: {missing}")


def _build_splits(df: pd.DataFrame, n_splits: int = 5, random_state: int = 42):
    y = df["label"].astype(int).to_numpy()
    splits = {
        "Stratified": list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(df, y)),
    }

    prot_groups = df["target_id"] if "target_id" in df.columns else df["protein_sequence"]
    drug_groups = df["drug_id"] if "drug_id" in df.columns else df["canonical_smiles"]

    splits["Target-Disjoint"] = list(GroupKFold(n_splits=n_splits).split(df, y, groups=prot_groups))
    splits["Drug-Disjoint"] = list(GroupKFold(n_splits=n_splits).split(df, y, groups=drug_groups))
    return splits


def _build_feature_cache(df: pd.DataFrame):
    proteins = list(dict.fromkeys(df["protein_sequence"].astype(str)))
    smiles = list(dict.fromkeys(df["canonical_smiles"].astype(str)))
    prot_embs = protein_conjoint_triad(proteins)
    prot_cache = {p: emb for p, emb in zip(proteins, prot_embs)}
    mol_cache = {s: get_morgan_fp(s) for s in smiles}
    return {"PROTEIN": prot_cache, "MORGAN": mol_cache}


def _train_eval_lgbm(train_df: pd.DataFrame, test_df: pd.DataFrame, cache: dict):
    for smi in pd.concat([train_df["canonical_smiles"], test_df["canonical_smiles"]]).astype(str).unique():
        if smi not in cache["MORGAN"]:
            cache["MORGAN"][smi] = get_morgan_fp(smi)

    xp_tr = np.array([cache["PROTEIN"][p] for p in train_df["protein_sequence"]], dtype=np.float32)
    xp_te = np.array([cache["PROTEIN"][p] for p in test_df["protein_sequence"]], dtype=np.float32)
    xm_tr = np.array([cache["MORGAN"][s] for s in train_df["canonical_smiles"]], dtype=np.float32)
    xm_te = np.array([cache["MORGAN"][s] for s in test_df["canonical_smiles"]], dtype=np.float32)

    x_tr = np.concatenate([xp_tr, xm_tr], axis=1)
    x_te = np.concatenate([xp_te, xm_te], axis=1)
    y_tr = train_df["label"].astype(int).to_numpy()
    y_te = test_df["label"].astype(int).to_numpy()

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr)
    x_te = scaler.transform(x_te)

    clf = lgb.LGBMClassifier(
        n_estimators=320,
        learning_rate=0.03,
        num_leaves=64,
        max_depth=10,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_lambda=0.05,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    clf.fit(x_tr, y_tr)

    scores = clf.predict_proba(x_te)[:, 1]
    yhat = clf.predict(x_te)
    return {
        "ROC-AUC": roc_auc_score(y_te, scores),
        "PR-AUC": average_precision_score(y_te, scores),
        "MCC": matthews_corrcoef(y_te, yhat),
        "F1": f1_score(y_te, yhat),
    }


def _augment_protein(train_df: pd.DataFrame, num_aug: int, seed: int):
    if num_aug <= 0:
        return train_df
    rows = [train_df]
    for idx, row in train_df.iterrows():
        muts = conservative_protein_mutants(row["protein_sequence"], count=num_aug, seed=seed + idx)
        for mut in muts[:num_aug]:
            new_row = row.copy()
            new_row["protein_sequence"] = mut
            rows.append(pd.DataFrame([new_row]))
    return pd.concat(rows, ignore_index=True)


def _augment_molecule(train_df: pd.DataFrame, num_aug: int):
    if num_aug <= 0:
        return train_df
    aug_rows = []
    for row_idx, row in train_df.iterrows():
        base = str(row["canonical_smiles"])
        mol = Chem.MolFromSmiles(base)
        if mol is None:
            continue
        for aug_idx in range(num_aug):
            rdBase.SeedRandomNumberGenerator(int((row_idx + 1) * 1009 + aug_idx * 9173))
            mutated = Chem.MolToSmiles(mol, doRandom=True)
            if mutated and mutated != base:
                new_row = row.copy()
                new_row["canonical_smiles"] = mutated
                aug_rows.append(new_row)
    if not aug_rows:
        return train_df
    return pd.concat([train_df, pd.DataFrame(aug_rows)], ignore_index=True)


def run(df: pd.DataFrame, seed: int = 42):
    df = _normalize_davis_columns(df)
    _validate_columns(df)
    splits = _build_splits(df, random_state=seed)
    cache = _build_feature_cache(df)

    score_cfg = ShiftScoreConfig(k_values=(1, 3, 5), aggregator="median")
    policy = ShiftAwareAugmentationPolicy(
        ShiftPolicyConfig(
            score_mode="robust_relative",
            low_thresholds={"protein": 0.12, "molecule": 0.18},
            high_thresholds={"protein": 0.30, "molecule": 0.45},
            low_budget=1,
            high_budget=4,
            dual_strength_ratio=0.90,
        )
    )

    results = []
    decisions = []

    fixed_methods = [
        ("Baseline (x0)", "none", 0),
        ("Fixed ProteinAug x4", "protein", 4),
        ("Fixed MolAug x1", "molecule", 1),
        ("Fixed MolAug x4", "molecule", 4),
    ]

    for protocol, folds in splits.items():
        for fold_idx, (tr_idx, te_idx) in enumerate(folds):
            train_df = df.iloc[tr_idx].copy()
            test_df = df.iloc[te_idx].copy()

            prot_train_values = list(dict.fromkeys(train_df["protein_sequence"].astype(str)))
            prot_test_values = list(dict.fromkeys(test_df["protein_sequence"].astype(str)))
            mol_train_values = list(dict.fromkeys(train_df["canonical_smiles"].astype(str)))
            mol_test_values = list(dict.fromkeys(test_df["canonical_smiles"].astype(str)))

            prot_report = compute_shift_report(
                [cache["PROTEIN"][s] for s in prot_train_values],
                [cache["PROTEIN"][s] for s in prot_test_values],
                config=score_cfg,
            )
            mol_report = compute_shift_report(
                [cache["MORGAN"][s] for s in mol_train_values],
                [cache["MORGAN"][s] for s in mol_test_values],
                config=score_cfg,
            )

            decision = policy.decide({"protein": prot_report, "molecule": mol_report})
            decisions.append(
                decision_row_from_reports(
                    protocol=protocol,
                    fold=fold_idx,
                    modality_reports={"protein": prot_report, "molecule": mol_report},
                    decision=decision,
                    unique_counts={
                        "protein": {"train_unique": len(prot_train_values), "test_unique": len(prot_test_values)},
                        "molecule": {"train_unique": len(mol_train_values), "test_unique": len(mol_test_values)},
                    },
                )
            )

            method_datasets = {"Baseline (x0)": train_df}
            method_datasets["Fixed ProteinAug x4"] = _augment_protein(train_df, 4, seed + fold_idx)
            method_datasets["Fixed MolAug x1"] = _augment_molecule(train_df, 1)
            method_datasets["Fixed MolAug x4"] = _augment_molecule(train_df, 4)

            adaptive_mode = decision["selected_mode"]
            adaptive_budget = int(decision["selected_budget"])
            if adaptive_mode == "protein":
                adaptive_df = _augment_protein(train_df, adaptive_budget, seed + fold_idx)
            elif adaptive_mode == "molecule":
                adaptive_df = _augment_molecule(train_df, adaptive_budget)
            elif adaptive_mode == "dual":
                adaptive_df = _augment_protein(_augment_molecule(train_df, adaptive_budget), adaptive_budget, seed + fold_idx)
            else:
                adaptive_df = train_df

            method_datasets["Shift-Aware Adaptive"] = adaptive_df

            for method, _, _ in fixed_methods + [("Shift-Aware Adaptive", adaptive_mode, adaptive_budget)]:
                metrics = _train_eval_lgbm(method_datasets[method], test_df, cache)
                results.append(
                    {
                        "Protocol": protocol,
                        "Fold": fold_idx,
                        "Method": method,
                        "DetectorMode": adaptive_mode,
                        "DetectorBudget": adaptive_budget,
                        **metrics,
                    }
                )

    pd.DataFrame(results).to_csv("results_exp8_dti_generalization.csv", index=False)
    pd.DataFrame(decisions).to_csv("results_exp8_policy_decisions.csv", index=False)

    summary = pd.DataFrame(results).groupby(["Protocol", "Method"])[["ROC-AUC", "PR-AUC", "MCC", "F1"]].agg(["mean", "std"])
    summary.to_csv("results_exp8_dti_generalization_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 8: Shift-aware DTI generalization on Davis")
    parser.add_argument("--dataset", type=str, required=True, help="Path to Davis CSV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Davis dataset not found: {dataset_path}. Provide a CSV with columns "
            f"['protein_sequence' or 'target_sequence','canonical_smiles','label'] and optional ['target_id','drug_id']."
        )
    run(pd.read_csv(dataset_path), seed=args.seed)
