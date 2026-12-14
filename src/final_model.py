"""Final models frozen at the Milestone 5 checkpoint (used in Milestone 7).

Nothing here reads the test set. The values come from src/config.py
(FINAL_REGRESSOR*, FINAL_CLASSIFIER*, FINAL_THRESHOLD), which records the students' decisions.
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.evaluation import fit_with_early_stopping, get_xy
from src.pipeline import build_model

# LightGBM classifier settings used in M4 and M5 (the number of trees is set by early stopping
# on an inner grouped split, exactly as in the cross-validation of notebook 05)
CLF_LGBM_SETTINGS = dict(n_estimators=5000, learning_rate=0.05, num_leaves=63, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8)
LOGREG_C = 10   # M3 choice


def require_frozen() -> None:
    """Refuse to go on if the binary-task decisions are not recorded in config yet."""
    missing = [n for n in ("FINAL_CLASSIFIER", "FINAL_CLASSIFIER_PARAMS", "FINAL_THRESHOLD")
               if getattr(config, n) is None]
    if missing:
        raise RuntimeError(f"Not frozen yet in src/config.py: {missing} (fill them from notebook 05).")


def build_final_regressor():
    return build_model(config.FINAL_REGRESSOR, **config.FINAL_REGRESSOR_PARAMS)


def build_final_classifier():
    require_frozen()
    if config.FINAL_CLASSIFIER == "lgbm_clf":
        return build_model("lgbm_clf", **CLF_LGBM_SETTINGS, **config.FINAL_CLASSIFIER_PARAMS)
    if config.FINAL_CLASSIFIER == "logreg":
        return build_model("logreg", C=LOGREG_C, **config.FINAL_CLASSIFIER_PARAMS)
    raise ValueError(f"unknown FINAL_CLASSIFIER {config.FINAL_CLASSIFIER!r}")


def fit_final_regressor(train: pd.DataFrame):
    X, y, _ = get_xy(train)
    return build_final_regressor().fit(X, y)


def fit_final_classifier(train: pd.DataFrame):
    """Returns (fitted pipeline, number of boosting rounds or None)."""
    Xb, yb, gb = get_xy(train, task="binary")
    pipe = build_final_classifier()
    if config.FINAL_CLASSIFIER == "lgbm_clf":
        return fit_with_early_stopping(pipe, Xb, yb, gb, task="binary")
    return pipe.fit(Xb, yb), None
