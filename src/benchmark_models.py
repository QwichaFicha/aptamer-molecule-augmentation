"""Fixed-input, fixed-budget learners. Test labels are used only by metrics()."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from functools import lru_cache
import random

import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score

# Keep the LightGBM 3.x / sklearn >=1.6 compatibility shim in one place.
from src import trainers as _legacy_compat
from src.benchmark_augmentation import balanced_sample_weights
from src.benchmark_data import canonical_smiles, molecule_info
from src.models import TwoTowerMLP, CNNDualEncoder, CanonicalCrossAttentionNet

MODEL_NAMES = ("LightGBM", "TwoTowerMLP", "CNNDualEncoder", "CrossAttention")
METRICS = ("ROC-AUC", "PR-AUC", "MCC", "F1")


@lru_cache(maxsize=100000)
def encode_sequence(sequence, seq_type, max_length=216):
    if len(sequence) > max_length:
        raise ValueError("Sequence exceeds configured length; silent truncation is forbidden")
    if seq_type not in ("RNA", "DNA") or not sequence:
        raise ValueError("Invalid sequence type or empty sequence")
    result = np.zeros((6, max_length), dtype=np.float32)
    alphabet = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}
    for i, base in enumerate(sequence):
        if base not in alphabet:
            raise ValueError(f"Invalid nucleotide: {base}")
        result[alphabet[base], i] = 1
        result[5, i] = float(seq_type == "RNA")
    return result


@lru_cache(maxsize=100000)
def encode_molecule(smiles):
    from rdkit import DataStructs
    fp = molecule_info(canonical_smiles(smiles))[0]
    out = np.zeros(1024, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, out)
    return out


def features(df, max_length=216):
    seq = np.stack([encode_sequence(r.sequence, r.type, max_length) for r in df.itertuples()])
    mol = np.stack([encode_molecule(s) for s in df.canonical_smiles])
    return seq, mol


def metrics(labels, predictions, threshold=0.5):
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if len(labels) != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("Invalid predictions")
    if set(labels) != {0, 1}:
        raise ValueError("Evaluation requires both classes; do not silently skip folds")
    hard = predictions >= threshold
    return {"ROC-AUC": float(roc_auc_score(labels, predictions)),
            "PR-AUC": float(average_precision_score(labels, predictions)),
            "MCC": float(matthews_corrcoef(labels, hard)),
            "F1": float(f1_score(labels, hard, zero_division=0))}


def fit_predict(train, test_features, model_name, seed, config):
    """The second argument contains covariates only, no evaluation labels."""
    if "label" in test_features.columns:
        raise ValueError("Do not pass held-out labels to fit_predict")
    if model_name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name}")
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    spatial, mol = features(train, config["max_length"])
    test_spatial, test_mol = features(test_features, config["max_length"])
    labels = train.label.to_numpy(dtype=np.float32)
    weights = balanced_sample_weights(train)
    if model_name == "LightGBM":
        params = {"n_estimators": config["lgbm_estimators"], "learning_rate": 0.03,
                  "num_leaves": 31, "max_depth": -1, "min_child_samples": 20,
                  "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 0.1,
                  "random_state": seed, "n_jobs": config["threads"], "verbosity": -1,
                  "deterministic": True, "force_col_wise": True}
        model = lgb.LGBMClassifier(**params)
        x = np.concatenate([spatial.reshape(len(train), -1), mol], axis=1)
        xt = np.concatenate([test_spatial.reshape(len(test_features), -1), test_mol], axis=1)
        model.fit(x, labels.astype(int), sample_weight=weights)
        return model.predict_proba(xt)[:, 1], {"params": params, "training_rows": len(train)}
    device = torch.device(config["device"])
    if model_name == "TwoTowerMLP":
        model = TwoTowerMLP(apt_dim=spatial.shape[1] * spatial.shape[2], mol_dim=mol.shape[1])
    elif model_name == "CNNDualEncoder":
        model = CNNDualEncoder(mol_dim=mol.shape[1])
    else:
        model = CanonicalCrossAttentionNet(mol_dim=mol.shape[1])
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xseq, xmol, y, w = [torch.as_tensor(x, device=device) for x in (spatial, mol, labels, weights)]
    generator = torch.Generator().manual_seed(seed)
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    # Fixed updates, with replacement, makes exposure independent of dataset size.
    # batch_size >=2 also handles tiny low-data subsets with BatchNorm.
    for _ in range(config["nn_updates"]):
        idx = torch.randint(len(train), (config["batch_size"],), generator=generator).to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        scores = model(xseq[idx], xseq[idx].flatten(1), xmol[idx])
        loss = (loss_fn(scores, y[idx]) * w[idx]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(test_features), config["batch_size"]):
            seq = torch.as_tensor(test_spatial[start:start + config["batch_size"]], device=device)
            mol = torch.as_tensor(test_mol[start:start + config["batch_size"]], device=device)
            preds.extend(torch.sigmoid(model(seq, seq.flatten(1), mol)).cpu().numpy().tolist())
    return np.asarray(preds), {"updates": config["nn_updates"], "batch_size": config["batch_size"],
                              "training_rows": len(train), "early_stopping": False, "threshold": 0.5,
                              "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4}
