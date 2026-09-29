import sklearn.utils.validation
import sklearn.utils

try:
    import lightgbm.sklearn
except Exception:
    lightgbm = None
else:
    _orig_LGBMCheckXY = lightgbm.sklearn._LGBMCheckXY

    def _patched_LGBMCheckXY(X, y, accept_sparse=True, force_all_finite=False, ensure_min_samples=2):
        try:
            return _orig_LGBMCheckXY(
                X,
                y,
                accept_sparse=accept_sparse,
                force_all_finite=force_all_finite,
                ensure_min_samples=ensure_min_samples,
            )
        except TypeError:
            return sklearn.utils.validation.check_X_y(
                X,
                y,
                accept_sparse=accept_sparse,
                ensure_all_finite=force_all_finite,
                ensure_min_samples=ensure_min_samples,
            )

    lightgbm.sklearn._LGBMCheckXY = _patched_LGBMCheckXY

    _orig_LGBMCheckArray = lightgbm.sklearn._LGBMCheckArray

    def _patched_LGBMCheckArray(X, accept_sparse=True, force_all_finite=False, ensure_min_samples=1):
        try:
            return _orig_LGBMCheckArray(
                X,
                accept_sparse=accept_sparse,
                force_all_finite=force_all_finite,
                ensure_min_samples=ensure_min_samples,
            )
        except TypeError:
            return sklearn.utils.validation.check_array(
                X,
                accept_sparse=accept_sparse,
                ensure_all_finite=force_all_finite,
                ensure_min_samples=ensure_min_samples,
            )

    lightgbm.sklearn._LGBMCheckArray = _patched_LGBMCheckArray
