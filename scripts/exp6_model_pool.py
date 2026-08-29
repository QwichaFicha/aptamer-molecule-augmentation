import numpy as np
import pandas as pd
from tqdm import tqdm
from src.augmenters import generate_exact_budget_augmentation
from src.models import TwoTowerMLP, CNNDualEncoder, CanonicalCrossAttentionNet
from src.trainers import train_eval_lgbm, train_eval_pytorch_model


def run(df_dataset, splits_dict, caches, struct_cache, precomputed_mol_mutants, ensure_cache_fn, device, seed=42):
    print("Experiment 6: model pool × augmentation (LightGBM + 3 DL architectures)")

    config_modes = [
        ("Baseline", "none", 0),
        ("best SeqAug x1", "seq", 1),
        ("best SeqAug x4", "seq", 4),
        ("best MolAug x1", "mol", 1),
        ("best MolAug x4", "mol", 4),
        ("best DualAug x1", "dual", 1),
        ("best DualAug x4", "dual", 4),
    ]

    models_map = {
        "LightGBM": None,
        "TwoTowerMLP": TwoTowerMLP,
        "CNNDualEncoder": CNNDualEncoder,
        "CrossAttention": CanonicalCrossAttentionNet
    }

    for split_name in ["Aptamer-Disjoint", "Molecule-Disjoint"]:
        splits = splits_dict[split_name]
        results_matrix = {cfg_name: {m: [] for m in models_map} for cfg_name, _, _ in config_modes}

        for fold_idx, (tr_idx, va_idx) in enumerate(tqdm(splits, desc=f"Exp 6: Model Pool ({split_name})")):
            train_df = df_dataset.iloc[tr_idx].copy()
            test_df = df_dataset.iloc[va_idx].copy()
            ensure_cache_fn(train_df)
            ensure_cache_fn(test_df)

            dsets = {}
            for cfg_name, mode, r in config_modes:
                if mode == "none":
                    dsets[cfg_name] = train_df
                else:
                    dsets[cfg_name] = generate_exact_budget_augmentation(train_df, mode, r, struct_cache,
                                                                         precomputed_mol_mutants, ensure_cache_fn,
                                                                         mut_seed=seed + fold_idx)

            for cfg_name, mode, r in config_modes:
                cur_tr = dsets[cfg_name]

                # 1. LightGBM
                auc_lgb = train_eval_lgbm(cur_tr, test_df, split_name, caches)
                results_matrix[cfg_name]["LightGBM"].append(auc_lgb)

                # 2. PyTorch Deep Learning Models
                for m_name, m_cls in models_map.items():
                    if m_cls is not None:
                        auc_dl = train_eval_pytorch_model(m_cls, cur_tr, test_df, m_name, split_name, caches, device,
                                                          max_epochs=50, patience=12, fold_seed=seed + fold_idx)
                        results_matrix[cfg_name][m_name].append(auc_dl)

        summary = []
        for cfg_name, _, _ in config_modes:
            row = {"Configuration": cfg_name}
            for m_name in models_map:
                vals = results_matrix[cfg_name][m_name]
                row[m_name] = f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
            summary.append(row)

        df_out = pd.DataFrame(summary).set_index("Configuration")
        print(f"\nModel Pool Summary Table: {split_name}")
        print(df_out.to_string())
        df_out.to_csv(f"results_exp6_model_pool_{split_name}.csv")