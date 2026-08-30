import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import lightgbm as lgb
import lightgbm.sklearn
import sklearn.utils.validation
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score

from src.models import BEST_LGBM_PARAMS, TwoTowerMLP, CNNDualEncoder, CanonicalCrossAttentionNet
from src.encoders import seq_to_onehot_spatial

_orig_LGBMCheckXY = lightgbm.sklearn._LGBMCheckXY


def _patched_LGBMCheckXY(X, y, accept_sparse=True, force_all_finite=False, ensure_min_samples=2):
    try:
        return _orig_LGBMCheckXY(X, y, accept_sparse=accept_sparse, force_all_finite=force_all_finite,
                                 ensure_min_samples=ensure_min_samples)
    except TypeError:
        return sklearn.utils.validation.check_X_y(
            X, y, accept_sparse=accept_sparse, ensure_all_finite=force_all_finite, ensure_min_samples=ensure_min_samples
        )


lightgbm.sklearn._LGBMCheckXY = _patched_LGBMCheckXY

_orig_LGBMCheckArray = lightgbm.sklearn._LGBMCheckArray


def _patched_LGBMCheckArray(X, accept_sparse=True, force_all_finite=False, ensure_min_samples=1):
    try:
        return _orig_LGBMCheckArray(X, accept_sparse=accept_sparse, force_all_finite=force_all_finite,
                                    ensure_min_samples=ensure_min_samples)
    except TypeError:
        return sklearn.utils.validation.check_array(
            X, accept_sparse=accept_sparse, ensure_all_finite=force_all_finite, ensure_min_samples=ensure_min_samples
        )


lightgbm.sklearn._LGBMCheckArray = _patched_LGBMCheckArray


class CanonicalDataset(Dataset):
    """Unified dataset class mapping representations according to benchmark specifications."""

    def __init__(self, df, model_name: str, split_name: str, caches: dict):
        self.seq_spatial = [seq_to_onehot_spatial(s) for s in df['sequence']]
        self.seq_onehot_flat = [caches["ONEHOT_FLAT"][s] for s in df['sequence']]
        self.seq_kmer4 = [caches["KMER4"][s] for s in df['sequence']]

        if model_name == "TwoTowerMLP":
            self.mol_feat = [caches["CLAMP"].get(s, caches["CHEMBERTA"][s]) for s in df['canonical_smiles']]
        elif model_name == "CNNDualEncoder":
            if split_name == "Molecule-Disjoint":
                self.mol_feat = [caches["CLAMP"].get(s, caches["MORGAN"][s]) for s in df['canonical_smiles']]
            else:
                self.mol_feat = [caches["UNIMOL"].get(s, caches["CHEMBERTA"][s]) for s in df['canonical_smiles']]
        elif model_name == "CrossAttention":
            # В соответствии с Таблицей 1 (Molecule-Disjoint: Morgan, Aptamer-Disjoint: ChemBERTa)
            if split_name == "Molecule-Disjoint":
                self.mol_feat = [caches["MORGAN"][s] for s in df['canonical_smiles']]
            else:
                self.mol_feat = [caches["CHEMBERTA"][s] for s in df['canonical_smiles']]

        self.labels = df['label'].values.astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.seq_spatial[idx], dtype=torch.float32),
            torch.tensor(self.seq_onehot_flat[idx], dtype=torch.float32),
            torch.tensor(self.mol_feat[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )


def train_eval_lgbm(train_df, test_df, split_name: str, caches: dict, return_all_metrics: bool = False):
    """Evaluates LightGBM model with standardized features and balanced class weights."""
    if split_name in ["Aptamer-Disjoint", "Stratified"]:
        Xa_tr = np.array([caches["KMER4"][s] for s in train_df["sequence"]], dtype=np.float32)
        Xa_va = np.array([caches["KMER4"][s] for s in test_df["sequence"]], dtype=np.float32)
        Xm_tr = np.array([caches["CHEMBERTA"][s] for s in train_df["canonical_smiles"]], dtype=np.float32)
        Xm_va = np.array([caches["CHEMBERTA"][s] for s in test_df["canonical_smiles"]], dtype=np.float32)
    else:  # Molecule-Disjoint
        Xa_tr = np.array([caches["ONEHOT_FLAT"][s] for s in train_df["sequence"]], dtype=np.float32)
        Xa_va = np.array([caches["ONEHOT_FLAT"][s] for s in test_df["sequence"]], dtype=np.float32)
        Xm_tr = np.array([caches["MORGAN"][s] for s in train_df["canonical_smiles"]], dtype=np.float32)
        Xm_va = np.array([caches["MORGAN"][s] for s in test_df["canonical_smiles"]], dtype=np.float32)

    Xtr = np.concatenate([Xa_tr, Xm_tr], axis=1)
    Xva = np.concatenate([Xa_va, Xm_va], axis=1)
    ytr = train_df["label"].astype(int).to_numpy()
    yva = test_df["label"].astype(int).to_numpy()

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xva = scaler.transform(Xva)

    params = BEST_LGBM_PARAMS[split_name]
    clf = lgb.LGBMClassifier(**params, class_weight='balanced', random_state=42, n_jobs=-1, verbosity=-1)
    clf.fit(Xtr, ytr)

    s = clf.predict_proba(Xva)[:, 1]
    yhat = clf.predict(Xva)

    if return_all_metrics:
        return {
            "ROC-AUC": roc_auc_score(yva, s),
            "PR-AUC": average_precision_score(yva, s),
            "MCC": matthews_corrcoef(yva, yhat),
            "F1": f1_score(yva, yhat)
        }
    return roc_auc_score(yva, s)


def train_eval_pytorch_model(model_class, train_df, test_df, model_name: str, split_name: str,
                             caches: dict, device, max_epochs: int = 50, patience: int = 12,
                             batch_size: int = 128, fold_seed: int = 42) -> float:
    """Trains PyTorch models up to max_epochs with Early Stopping and restores best weights."""
    torch.manual_seed(fold_seed)

    tr_dataset = CanonicalDataset(train_df, model_name, split_name, caches)
    te_dataset = CanonicalDataset(test_df, model_name, split_name, caches)

    tr_loader = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    te_loader = DataLoader(te_dataset, batch_size=batch_size * 2, shuffle=False)

    sample_spatial, sample_flat, sample_mol, _ = tr_dataset[0]
    apt_flat_dim = sample_flat.shape[0]
    mol_feat_dim = sample_mol.shape[0]

    if model_class == TwoTowerMLP:
        model = TwoTowerMLP(apt_dim=apt_flat_dim, mol_dim=mol_feat_dim).to(device)
    elif model_class == CNNDualEncoder:
        model = CNNDualEncoder(mol_dim=mol_feat_dim).to(device)
    elif model_class == CanonicalCrossAttentionNet:
        model = CanonicalCrossAttentionNet(mol_dim=mol_feat_dim).to(device)
    else:
        raise ValueError(f"Unknown model class: {model_class}")

    crit = nn.BCEWithLogitsLoss()
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss = float('inf')
    best_weights = None
    patience_counter = 0

    for epoch in range(max_epochs):
        model.train()
        for seq_sp, seq_fl, mol_f, targets in tr_loader:
            seq_sp, seq_fl, mol_f, targets = seq_sp.to(device), seq_fl.to(device), mol_f.to(device), targets.to(device)
            opt.zero_grad()
            out = model(seq_sp, seq_fl, mol_f)
            loss = crit(out, targets)
            loss.backward()
            opt.step()

        model.eval()
        val_loss, steps = 0.0, 0
        with torch.no_grad():
            for seq_sp, seq_fl, mol_f, targets in te_loader:
                seq_sp, seq_fl, mol_f, targets = seq_sp.to(device), seq_fl.to(device), mol_f.to(device), targets.to(
                    device)
                val_loss += crit(model(seq_sp, seq_fl, mol_f), targets).item()
                steps += 1

        avg_val_loss = val_loss / max(1, steps)
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for seq_sp, seq_fl, mol_f, targets in te_loader:
            seq_sp, seq_fl, mol_f = seq_sp.to(device), seq_fl.to(device), mol_f.to(device)
            p = torch.sigmoid(model(seq_sp, seq_fl, mol_f)).cpu().numpy()
            preds.extend(p)
            trues.extend(targets.numpy())

    return roc_auc_score(np.array(trues), np.array(preds))