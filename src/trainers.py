import lightgbm.sklearn
import sklearn.utils.validation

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


def train_eval_lgbm(train_df, test_df, split_name, caches, return_all_metrics=False, fold_seed=42):
    """Compatibility adapter; standardized features and parameters for every split."""
    from src.benchmark_models import fit_predict, metrics
    config = _compat_config()
    pred, _ = fit_predict(train_df, test_df.drop(columns="label"), "LightGBM", fold_seed, config)
    scores = metrics(test_df.label.to_numpy(), pred)
    return scores if return_all_metrics else scores["ROC-AUC"]


def _compat_config():
    return {"threads": 1, "max_length": 216, "lgbm_estimators": 200,
            "nn_updates": 1000, "batch_size": 128, "device": "cpu"}


def train_eval_pytorch_model(model_class, train_df, test_df, model_name, split_name,
                             caches, device, max_epochs=50, patience=12,
                             batch_size=128, fold_seed=42):
    """Compatibility adapter using a fixed budget, NEVER test-based early stopping.

    max_epochs/patience are retired. Use run_all.py --nn-updates for a recorded run.
    """
    import warnings
    from src.benchmark_models import fit_predict, metrics
    warnings.warn("Legacy epoch/patience arguments are retired; using 1000 fixed updates. "
                  "Use run_all.py for a reproducible run manifest.", FutureWarning, stacklevel=2)
    config = dict(_compat_config(), device=str(device), batch_size=batch_size)
    pred, _ = fit_predict(train_df, test_df.drop(columns="label"), model_name, fold_seed, config)
    return metrics(test_df.label.to_numpy(), pred)["ROC-AUC"]
