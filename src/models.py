import torch
import torch.nn as nn

BEST_LGBM_PARAMS = {
    "Molecule-Disjoint": {
        'n_estimators': 289, 'learning_rate': 0.010037, 'num_leaves': 98,
        'max_depth': 11, 'subsample': 0.84, 'colsample_bytree': 0.60, 'reg_lambda': 0.2657
    },
    "Aptamer-Disjoint": {
        'n_estimators': 350, 'learning_rate': 0.035, 'num_leaves': 64,
        'max_depth': 8, 'subsample': 0.85, 'colsample_bytree': 0.65, 'reg_lambda': 0.1
    },
    "Stratified": {
        'n_estimators': 450, 'learning_rate': 0.03, 'num_leaves': 64,
        'max_depth': 10, 'subsample': 0.85, 'colsample_bytree': 0.8, 'reg_lambda': 0.01
    }
}

class TwoTowerMLP(nn.Module):
    def __init__(self, apt_dim: int, mol_dim: int, embed_dim: int = 128):
        super().__init__()
        self.apt_tower = nn.Sequential(
            nn.Linear(apt_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU()
        )
        self.mol_tower = nn.Sequential(
            nn.Linear(mol_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, embed_dim), nn.BatchNorm1d(embed_dim), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, seq_spatial, seq_flat, mol_feat):
        apt_emb = self.apt_tower(seq_flat)
        mol_emb = self.mol_tower(mol_feat)
        return self.classifier(torch.cat([apt_emb, mol_emb], dim=-1)).squeeze(-1)

class CNNDualEncoder(nn.Module):
    def __init__(self, mol_dim: int):
        super().__init__()
        self.apt_cnn = nn.Sequential(
            nn.Conv1d(6, 64, kernel_size=5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten()
        )
        self.mol_mlp = nn.Sequential(
            nn.Linear(mol_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, seq_spatial, seq_flat, mol_feat):
        apt_emb = self.apt_cnn(seq_spatial)
        mol_emb = self.mol_mlp(mol_feat)
        return self.classifier(torch.cat([apt_emb, mol_emb], dim=-1)).squeeze(-1)

class CanonicalCrossAttentionNet(nn.Module):
    def __init__(self, mol_dim: int = 768, d_model: int = 128, nhead: int = 4):
        super().__init__()
        self.apt_proj = nn.Linear(6, d_model)
        self.mol_proj = nn.Linear(mol_dim, d_model)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model * 2, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, seq_spatial, seq_flat, mol_feat):
        apt_seq = seq_spatial.transpose(1, 2)
        apt_emb = self.apt_proj(apt_seq)
        mol_tok = self.mol_proj(mol_feat).unsqueeze(1)
        attn_out, _ = self.cross_attn(query=mol_tok, key=apt_emb, value=apt_emb)
        mol_context = self.norm(mol_tok + attn_out).squeeze(1)
        apt_pool = apt_emb.mean(dim=1)
        return self.classifier(torch.cat([apt_pool, mol_context], dim=-1)).squeeze(-1)