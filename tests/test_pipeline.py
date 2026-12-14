"""Fold test for the preprocessing pipeline (Milestone 2).

Fits each preprocessor variant on one GroupKFold training fold and transforms
the held-out fold plus a few rows with categories never seen in training.
Checks: no error, same number of columns, no NaN/inf in the output.

Run from the project root:  python -m tests.test_pipeline
(plain asserts, no extra test library needed)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from src import config
from src.data import load_train
from src.evaluation import get_xy, group_kfold
from src.pipeline import build_preprocessor

VARIANTS = [
    dict(model_family="linear", price_strategy="median", encoding="target"),
    dict(model_family="linear", price_strategy="country_median", encoding="target"),
    dict(model_family="linear", price_strategy="iterative", encoding="target"),
    dict(model_family="tree", price_strategy="median", encoding="target"),
    dict(model_family="linear", price_strategy="median", encoding="onehot"),
    dict(model_family="linear", price_strategy="median", encoding="target", task="binary"),
    # Milestone 4: NaN kept on purpose for boosting; native categoricals for CatBoost
    dict(model_family="tree", price_strategy="native", encoding="target"),
    dict(model_family="tree", price_strategy="country_median", encoding="native_cat"),
]
NAN_ALLOWED = {"native"}     # these variants must keep NaN in the price features


def unseen_rows() -> pd.DataFrame:
    """Rows with brand-new categories and missing values everywhere."""
    return pd.DataFrame({
        "country": ["Atlantis", None, "France"],
        "province": ["Nowhere", None, "Bordeaux"],
        "region_1": ["New Region", None, None],
        "region_2": ["New Region 2", None, None],
        "variety": ["Unknown Grape Blend", None, "Merlot"],
        "winery": ["Brand New Winery", None, "Another New Winery"],
        "designation": ["Cuvee X", None, None],
        "price": [np.nan, 12.0, 5000.0],
        "vintage": [np.nan, 2030.0, 1950.0],
    })


def _as_dense(Z):
    return Z.toarray() if sparse.issparse(Z) else np.asarray(Z, dtype=float)


def run(sample: int | None = 30_000, verbose: bool = True) -> None:
    train = load_train()
    if sample:
        train = train.sample(sample, random_state=config.RANDOM_STATE)
    task_xy = {t: get_xy(train, task=t) for t in ("regression", "binary")}
    X, _, groups = task_xy["regression"]
    fit_idx, val_idx = next(group_kfold(5).split(X, groups=groups))
    X_val = pd.concat([X.iloc[val_idx], unseen_rows()], ignore_index=True)

    for params in VARIANTS:
        y = task_xy[params.get("task", "regression")][1]
        prep = build_preprocessor(**params)
        Z_fit = prep.fit_transform(X.iloc[fit_idx], y.iloc[fit_idx])
        Z_val = prep.transform(X_val)
        assert Z_fit.shape[1] == Z_val.shape[1], f"column mismatch for {params}"
        n_cols = Z_val.shape[1]
        if params.get("encoding") == "native_cat":
            cats = Z_val[config.CATEGORICAL_COLS]
            assert cats.notna().all().all(), "missing categories must be filled with 'missing'"
            Z_val = Z_val.drop(columns=config.CATEGORICAL_COLS)
        Z_val = _as_dense(Z_val)
        if params.get("price_strategy") in NAN_ALLOWED:
            assert np.isnan(Z_val[:, 0]).any(), "native strategy must keep missing prices as NaN"
            Z_val = np.nan_to_num(Z_val, nan=0.0)
        assert np.isfinite(Z_val).all(), f"NaN/inf in transformed validation fold for {params}"
        n_names = len(prep.get_feature_names_out())
        assert n_names == n_cols, f"feature names mismatch for {params}"
        if verbose:
            print(f"OK  {params} -> {n_cols} features")
    print("All fold tests passed.")


if __name__ == "__main__":
    run()
