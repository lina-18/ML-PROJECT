"""Cross-validation helpers and metrics (started in M2, extended in M3+).

All CV is grouped by title (GroupKFold), so a wine never appears in both the
training and the validation fold.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import (GridSearchCV, GroupKFold, StratifiedGroupKFold,
                                     cross_validate, train_test_split)

from src import config

REG_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def group_kfold(n_splits: int = 5) -> GroupKFold:
    # GroupKFold without shuffling is deterministic: same folds every run.
    return GroupKFold(n_splits=n_splits)


def get_xy(df: pd.DataFrame, task: str = "regression"):
    """Model inputs X (pre-review columns only), target y and groups."""
    X = df[config.INPUT_COLS]
    y = df[config.TARGET].astype(float)
    if task == "binary":
        y = (df[config.TARGET] >= config.OUTSTANDING_THRESHOLD).astype(int)
    return X, y, df[config.GROUP_COL]


def cv_regression(pipe, X, y, groups, name: str = "", n_splits: int = 5, n_jobs: int = 1) -> dict:
    """GroupKFold CV; returns mean and std over folds for MAE, RMSE, R2 and fit time."""
    t0 = time.perf_counter()
    res = cross_validate(pipe, X, y, groups=groups, cv=group_kfold(n_splits),
                         scoring=REG_SCORING, n_jobs=n_jobs)
    out = {"model": name}
    for key in REG_SCORING:
        vals = res[f"test_{key}"]
        vals = -vals if key != "r2" else vals
        out[f"{key}_mean"] = vals.mean()
        out[f"{key}_std"] = vals.std(ddof=1)
        if key == "mae":
            out["mae_folds"] = np.round(vals, 5).tolist()  # same folds for every model -> paired comparisons
    out["fit_time_s"] = res["fit_time"].mean()
    out["total_time_s"] = time.perf_counter() - t0
    return out


BIN_SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "recall": "recall",
    "precision": "precision",
}


def stratified_group_kfold(n_splits: int = 5) -> StratifiedGroupKFold:
    """Binary task: keeps the share of >= 90 wines similar in every fold, grouped by title."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)


def cv_binary(pipe, X, y, groups, name: str = "", n_splits: int = 5, n_jobs: int = 1) -> dict:
    """StratifiedGroupKFold CV for the binary task (threshold 0.5 for F1/recall/precision)."""
    res = cross_validate(pipe, X, y, groups=groups, cv=stratified_group_kfold(n_splits),
                         scoring=BIN_SCORING, n_jobs=n_jobs)
    out = {"model": name}
    for key in BIN_SCORING:
        out[f"{key}_mean"] = res[f"test_{key}"].mean()
        out[f"{key}_std"] = res[f"test_{key}"].std(ddof=1)
    out["fit_time_s"] = res["fit_time"].mean()
    return out


def format_binary_table(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    table = pd.DataFrame({"model": df["model"]})
    for key in BIN_SCORING:
        table[key.upper().replace("_", "-")] = [f"{m:.3f} ± {s:.3f}"
                                                for m, s in zip(df[f"{key}_mean"], df[f"{key}_std"])]
    table["fit time (s)"] = df["fit_time_s"].round(1)
    return table.iloc[df["pr_auc_mean"].argsort()[::-1]].reset_index(drop=True)


def stratified_subsample(df: pd.DataFrame, n: int = 20_000) -> pd.DataFrame:
    """Subsample of n training rows, stratified by binned points (brief 4.5).

    Used only for kernel SVM and k-NN, which are too slow on ~96k rows.
    Bins: 80-84, 85-87, 88-89, 90-92, 93-100 (same as in M2).
    """
    bins = pd.cut(df[config.TARGET], [79, 84, 87, 89, 92, 100])
    sub, _ = train_test_split(df, train_size=n, stratify=bins, random_state=config.RANDOM_STATE)
    return sub.sort_index()


def grid_search(pipe, param_grid: dict, X, y, groups, n_jobs: int = -1) -> pd.DataFrame:
    """Grouped 5-fold grid search on MAE. Returns one row per parameter combination.

    Note: the best score of a grid search is slightly optimistic (the same folds
    choose and evaluate the parameters); nested CV in M5 removes this bias.
    """
    gs = GridSearchCV(pipe, param_grid, cv=group_kfold(5), scoring="neg_mean_absolute_error",
                      n_jobs=n_jobs, return_train_score=False)
    gs.fit(X, y, groups=groups)
    res = pd.DataFrame(gs.cv_results_)
    params = [c for c in res.columns if c.startswith("param_")]
    out = res[params].copy()
    out.columns = [c.replace("param_model__", "") for c in params]
    out["mae_mean"] = -res["mean_test_score"]
    out["mae_std"] = res["std_test_score"] * np.sqrt(5 / 4)  # sklearn uses ddof=0 -> ddof=1
    out["fit_time_s"] = res["mean_fit_time"]
    return out.sort_values("mae_mean").reset_index(drop=True)


def format_table(rows: list[dict]) -> pd.DataFrame:
    """Readable comparison table: 'mean ± std' strings plus numeric MAE for sorting."""
    df = pd.DataFrame(rows)
    table = pd.DataFrame({"model": df["model"]})
    for key in REG_SCORING:
        table[key.upper()] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(df[f"{key}_mean"], df[f"{key}_std"])]
    table["fit time (s)"] = df["fit_time_s"].round(1)
    table["_mae"] = df["mae_mean"]
    return table.sort_values("_mae").drop(columns="_mae").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Milestone 4: gradient boosting with early stopping on an INNER split
# ---------------------------------------------------------------------------
def _fit_early_stopping(model, X_fit, y_fit, X_stop, y_stop, task: str, rounds: int) -> int:
    """Fits a LightGBM or CatBoost model, stopping when the inner-split score stops improving.

    Returns the number of boosting rounds kept.
    """
    from catboost import CatBoostClassifier, CatBoostRegressor
    from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping

    if isinstance(model, (LGBMRegressor, LGBMClassifier)):
        model.set_params(metric="l1" if task == "regression" else "binary_logloss")
        model.fit(X_fit, y_fit, eval_X=(X_stop,), eval_y=(y_stop,),
                  callbacks=[early_stopping(rounds, verbose=False)])
        return int(model.best_iteration_)
    if isinstance(model, (CatBoostRegressor, CatBoostClassifier)):
        model.set_params(eval_metric="MAE" if task == "regression" else "Logloss",
                         early_stopping_rounds=rounds, use_best_model=True)
        model.fit(X_fit, y_fit, eval_set=(X_stop, y_stop))
        return int(model.get_best_iteration()) + 1
    raise TypeError(f"Early stopping not implemented for {type(model).__name__}")


def fit_with_early_stopping(pipe, X, y, groups, task: str = "regression",
                            inner_size: float = 0.1, rounds: int = 100):
    """Fits a boosting Pipeline on (X, y) with early stopping on an inner grouped split.

    10 % of the titles of (X, y) are set aside (GroupShuffleSplit) as the early-stopping
    set; the preprocessor and the booster are fitted on the other 90 % only.
    Returns (fitted Pipeline, number of boosting rounds kept).
    """
    from copy import deepcopy

    from sklearn.base import clone
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import Pipeline

    X, y, groups = X.reset_index(drop=True), pd.Series(np.asarray(y)), pd.Series(np.asarray(groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=inner_size, random_state=config.RANDOM_STATE)
    fit_idx, stop_idx = next(inner.split(X, groups=groups))
    prep = clone(pipe.named_steps["prep"])
    model = deepcopy(pipe.named_steps["model"])  # unfitted copy (sklearn's clone() rejects CatBoost cat_features)
    Z_fit = prep.fit_transform(X.iloc[fit_idx], y.iloc[fit_idx])
    Z_stop = prep.transform(X.iloc[stop_idx])
    n_iter = _fit_early_stopping(model, Z_fit, y.iloc[fit_idx], Z_stop, y.iloc[stop_idx], task, rounds)
    return Pipeline([("prep", prep), ("model", model)]), n_iter


def cv_early_stopping(pipe, X, y, groups, name: str = "", task: str = "regression",
                      n_splits: int = 5, inner_size: float = 0.1, rounds: int = 100):
    """Outer grouped CV for boosting models with early stopping.

    In every outer fold:
      1. the outer TRAINING part is split again (GroupShuffleSplit, 10 %, grouped by title)
         into a fitting part and an early-stopping part;
      2. the preprocessor is fitted on the fitting part only;
      3. the booster is fitted on the fitting part and stops when the score on the
         early-stopping part has not improved for `rounds` rounds;
      4. the outer VALIDATION fold, never seen in steps 1-3, gives the score.
    The outer folds are the same as in `cv_regression` / `cv_binary` (paired comparisons).

    Returns (summary dict, out-of-fold predictions as a numpy array).
    """
    from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                                 precision_score, r2_score, recall_score, roc_auc_score,
                                 root_mean_squared_error)

    outer = group_kfold(n_splits) if task == "regression" else stratified_group_kfold(n_splits)
    X, y, groups = X.reset_index(drop=True), pd.Series(np.asarray(y)), pd.Series(np.asarray(groups))
    oof = np.full(len(y), np.nan)
    scores, iters, fit_times = [], [], []
    for tr, va in outer.split(X, y, groups):
        t0 = time.perf_counter()
        fitted, n_iter = fit_with_early_stopping(pipe, X.iloc[tr], y.iloc[tr], groups.iloc[tr],
                                                 task=task, inner_size=inner_size, rounds=rounds)
        iters.append(n_iter)
        fit_times.append(time.perf_counter() - t0)
        prep, model = fitted.named_steps["prep"], fitted.named_steps["model"]

        Z_va = prep.transform(X.iloc[va])
        y_va = y.iloc[va].to_numpy()
        if task == "regression":
            p = model.predict(Z_va)
            scores.append({"mae": mean_absolute_error(y_va, p), "rmse": root_mean_squared_error(y_va, p),
                           "r2": r2_score(y_va, p)})
        else:
            p = model.predict_proba(Z_va)[:, 1]
            hard = (p >= 0.5).astype(int)
            scores.append({"pr_auc": average_precision_score(y_va, p), "roc_auc": roc_auc_score(y_va, p),
                           "f1": f1_score(y_va, hard), "recall": recall_score(y_va, hard),
                           "precision": precision_score(y_va, hard, zero_division=0)})
        oof[va] = p

    df = pd.DataFrame(scores)
    out = {"model": name}
    for key in df.columns:
        out[f"{key}_mean"] = df[key].mean()
        out[f"{key}_std"] = df[key].std(ddof=1)
    if task == "regression":
        out["mae_folds"] = np.round(df["mae"].to_numpy(), 5).tolist()
    out["best_iterations"] = iters
    out["fit_time_s"] = float(np.mean(fit_times))
    return out, oof


# ---------------------------------------------------------------------------
# Milestone 5: randomized search and nested cross-validation
# ---------------------------------------------------------------------------
def random_search(pipe, distributions: dict, X, y, groups, n_iter: int = 40, n_splits: int = 5,
                  n_jobs: int = -1):
    """RandomizedSearchCV on MAE with GroupKFold by title (seeded).

    Returns (fitted search, tidy results DataFrame sorted by MAE, fold MAEs of the best candidate).
    The best CV score is optimistic (the same folds choose and evaluate); nested CV corrects this.
    """
    from sklearn.model_selection import RandomizedSearchCV

    search = RandomizedSearchCV(pipe, distributions, n_iter=n_iter, cv=group_kfold(n_splits),
                                scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE,
                                n_jobs=n_jobs, refit=False, return_train_score=False)
    search.fit(X, y, groups=groups)
    res = pd.DataFrame(search.cv_results_)
    params = [c for c in res.columns if c.startswith("param_")]
    out = res[params].copy()
    out.columns = [c.replace("param_model__", "") for c in params]
    out["mae_mean"] = -res["mean_test_score"]
    out["mae_std"] = res["std_test_score"] * np.sqrt(n_splits / (n_splits - 1))  # ddof=1
    out["fit_time_s"] = res["mean_fit_time"]
    best = int(np.argmax(res["mean_test_score"]))
    best_folds = [-res.loc[best, f"split{k}_test_score"] for k in range(n_splits)]
    return search, out.sort_values("mae_mean").reset_index(drop=True), np.round(best_folds, 5).tolist()


def nested_cv(pipe, distributions: dict, X, y, groups, n_outer: int = 5, n_inner: int = 3,
              n_iter: int = 40, n_jobs: int = -1, verbose: bool = True):
    """Nested CV: outer GroupKFold(n_outer) for evaluation, inner RandomizedSearchCV
    (GroupKFold(n_inner), n_iter candidates) for tuning, refitted on each outer training part.

    The outer validation fold is never used for tuning, so the outer scores estimate the
    performance of the whole procedure "tune with randomized search, then fit".
    Outer folds are the same as for every other model (paired comparisons).
    Returns (summary dict, DataFrame of chosen parameters per outer fold, OOF predictions).
    """
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
    from sklearn.model_selection import RandomizedSearchCV
    from scipy.stats import spearmanr

    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y, dtype=float))
    groups = pd.Series(np.asarray(groups))
    oof = np.full(len(y), np.nan)
    scores, chosen = [], []
    for k, (tr, va) in enumerate(group_kfold(n_outer).split(X, y, groups)):
        t0 = time.perf_counter()
        search = RandomizedSearchCV(pipe, distributions, n_iter=n_iter, cv=group_kfold(n_inner),
                                    scoring="neg_mean_absolute_error", random_state=config.RANDOM_STATE,
                                    n_jobs=n_jobs, refit=True)
        search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
        p = search.predict(X.iloc[va])
        oof[va] = p
        y_va = y.iloc[va]
        scores.append({"mae": mean_absolute_error(y_va, p), "rmse": root_mean_squared_error(y_va, p),
                       "r2": r2_score(y_va, p), "spearman": spearmanr(y_va, p).statistic})
        chosen.append({"outer fold": k + 1, "inner CV MAE": -search.best_score_,
                       "outer MAE": scores[-1]["mae"],
                       **{kk.replace("model__", ""): v for kk, v in search.best_params_.items()}})
        if verbose:
            print(f"outer fold {k + 1}: inner MAE {-search.best_score_:.4f} | outer MAE {scores[-1]['mae']:.4f} "
                  f"| {time.perf_counter() - t0:.0f} s")
    df = pd.DataFrame(scores)
    out = {}
    for key in df.columns:
        out[f"{key}_mean"] = df[key].mean()
        out[f"{key}_std"] = df[key].std(ddof=1)
    out["mae_folds"] = np.round(df["mae"].to_numpy(), 5).tolist()
    return out, pd.DataFrame(chosen), oof
