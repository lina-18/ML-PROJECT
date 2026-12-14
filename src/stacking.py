"""Out-of-fold stacking (Milestone 4, students' decision 2026-12-07).

Base models: ElasticNet + Random Forest + LightGBM. Meta-learner: Ridge.
Every split is grouped by title.

How the stack is evaluated without leakage (two levels of GroupKFold):

  outer fold k (GroupKFold(5), same folds as every other model):
    1. on the outer TRAINING part only, an inner GroupKFold(5) produces
       out-of-fold predictions of the 3 base models -> matrix Z_train (n_train x 3);
       each row is predicted by base models that never saw its title;
    2. the Ridge meta-learner is fitted on (Z_train, y_train);
    3. the 3 base models are refitted on the whole outer training part and
       predict the outer VALIDATION fold -> Z_val;
    4. stack prediction = meta.predict(Z_val), scored on the validation fold.

The outer validation fold is never used in steps 1-3. Step 3 also gives each base
model's own score on the same outer folds (paired comparison with the stack).
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src import config
from src.evaluation import fit_with_early_stopping, group_kfold


def sklearn_fitter(pipe) -> Callable:
    """Base model fitted with a plain .fit (ElasticNet, Random Forest)."""
    def fit(X, y, groups):
        return clone(pipe).fit(X, y)
    return fit


def early_stopping_fitter(pipe) -> Callable:
    """Base model fitted with early stopping on an inner grouped split (LightGBM)."""
    def fit(X, y, groups):
        return fit_with_early_stopping(pipe, X, y, groups)[0]
    return fit


def _scores(y_true, pred) -> dict:
    return {"mae": mean_absolute_error(y_true, pred), "rmse": root_mean_squared_error(y_true, pred),
            "r2": r2_score(y_true, pred)}


def cv_stacking(base: dict[str, Callable], X, y, groups, meta=None,
                n_outer: int = 5, n_inner: int = 5, verbose: bool = True):
    """Nested grouped CV of an OOF stack. See the module docstring.

    base : {name: fitter}, a fitter takes (X, y, groups) and returns a fitted model.
    Returns (dict of summaries {"stack": ..., name: ...}, meta coefficients per fold as DataFrame,
             out-of-fold stack predictions).
    """
    meta = meta if meta is not None else Ridge(alpha=1.0)
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float))
    groups = pd.Series(np.asarray(groups))
    names = list(base)
    fold_scores = {n: [] for n in ["stack"] + names}
    coefs, oof = [], np.full(len(y), np.nan)

    for k, (tr, va) in enumerate(group_kfold(n_outer).split(X, y, groups)):
        t0 = time.perf_counter()
        X_tr, y_tr, g_tr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True), \
            groups.iloc[tr].reset_index(drop=True)

        # 1. inner OOF predictions on the outer training part
        Z_tr = np.zeros((len(tr), len(names)))
        for itr, iva in group_kfold(n_inner).split(X_tr, y_tr, g_tr):
            for j, n in enumerate(names):
                model = base[n](X_tr.iloc[itr], y_tr.iloc[itr], g_tr.iloc[itr])
                Z_tr[iva, j] = model.predict(X_tr.iloc[iva])

        # 2. meta-learner on the inner OOF predictions
        m = clone(meta).fit(Z_tr, y_tr)
        coefs.append({"fold": k + 1, "intercept": m.intercept_, **dict(zip(names, m.coef_))})

        # 3. base models refitted on the whole outer training part -> outer validation fold
        Z_va = np.zeros((len(va), len(names)))
        for j, n in enumerate(names):
            Z_va[:, j] = base[n](X_tr, y_tr, g_tr).predict(X.iloc[va])
            fold_scores[n].append(_scores(y.iloc[va], Z_va[:, j]))

        # 4. stack prediction
        pred = m.predict(Z_va)
        oof[va] = pred
        fold_scores["stack"].append(_scores(y.iloc[va], pred))
        if verbose:
            print(f"outer fold {k + 1}: stack MAE {fold_scores['stack'][-1]['mae']:.4f} | "
                  + " | ".join(f"{n} {fold_scores[n][-1]['mae']:.4f}" for n in names)
                  + f" | {time.perf_counter() - t0:.0f} s")

    summaries = {}
    for n, rows in fold_scores.items():
        df = pd.DataFrame(rows)
        out = {"model": n}
        for key in df.columns:
            out[f"{key}_mean"] = df[key].mean()
            out[f"{key}_std"] = df[key].std(ddof=1)
        out["mae_folds"] = np.round(df["mae"].to_numpy(), 5).tolist()
        summaries[n] = out
    return summaries, pd.DataFrame(coefs), oof
