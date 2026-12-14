"""One-shot final evaluation on the test set (Milestone 7).

Brief rule: the test set is evaluated exactly once, after the students confirm it at the M7 checkpoint.

Guard:
1. `run()` needs the exact confirmation phrase `config.FINAL_CONFIRM_PHRASE`.
2. A lock file (`config.FINAL_LOCK_FILE`) is written *before* the test set is read. If it exists,
   `run()` refuses to start again, even if the previous run crashed (the test set may have been seen).
   Re-running notebook 07 then only reloads the saved results (`load_results()`).
3. Every choice is read from `src/config.py` (frozen at the M5 checkpoint); nothing is tuned here.

What it does:
- fits the frozen regressor and classifier on the full training set, exactly as in cross-validation;
- predicts the test set once;
- computes the regression metrics and the binary metrics at the frozen threshold, with 95 % bootstrap
  intervals (resampling titles, 1,000 draws);
- saves the aggregated results to `results/tables/m7_test_*.csv` (no row-level test data);
- saves the fitted models with joblib to `models/` (git-ignored), with a metadata file used by the API.

Command line:  python -m src.final_evaluation --confirm "I confirm the one-shot final test evaluation"
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, root_mean_squared_error)

from src import config
from src.data import load_train
from src.evaluation import get_xy
from src.final_model import fit_final_classifier, fit_final_regressor, require_frozen

N_BOOT = 1000


def _reg_metrics(y, pred) -> dict:
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred), "Spearman": spearmanr(y, pred).statistic}


def _bin_metrics(y, proba, thr) -> dict:
    hard = (proba >= thr).astype(int)
    fp = int(((hard == 1) & (y == 0)).sum())
    fn = int(((hard == 0) & (y == 1)).sum())
    return {"PR-AUC": average_precision_score(y, proba), "ROC-AUC": roc_auc_score(y, proba),
            "precision": precision_score(y, hard, zero_division=0), "recall": recall_score(y, hard),
            "F1": f1_score(y, hard), "expected cost per wine": (config.COST_FP * fp + config.COST_FN * fn) / len(y)}


def _bootstrap(fn, groups, *arrays) -> dict:
    """95 % percentile intervals, resampling titles (the unit of the split) with replacement."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    codes, uniq = pd.factorize(groups)
    rows_of = pd.Series(np.arange(len(codes))).groupby(codes).apply(np.array).to_numpy()
    draws = []
    for _ in range(N_BOOT):
        idx = np.concatenate(rows_of[rng.integers(0, len(uniq), len(uniq))])
        draws.append(fn(*(a[idx] for a in arrays)))
    df = pd.DataFrame(draws)
    return {k: (df[k].quantile(0.025), df[k].quantile(0.975)) for k in df}


def _reference_stats(train: pd.DataFrame) -> dict:
    """Training-data summary saved with the model, for the API warnings and the monitoring plan."""
    price = train["price"].dropna()
    return {
        "n_train": int(len(train)),
        "price_quantiles": {str(q): float(price.quantile(q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "price_missing_share": float(train["price"].isna().mean()),
        "country_shares": train["country"].value_counts(normalize=True).round(5).to_dict(),
        "vintage_range": [float(train["vintage"].min()), float(train["vintage"].max())],
        "known_categories": {c: sorted(train[c].dropna().unique().tolist()) for c in config.CATEGORICAL_COLS},
    }


def load_results() -> dict:
    if not config.FINAL_LOCK_FILE.exists():
        raise FileNotFoundError("The final test evaluation has not been run.")
    return json.loads(config.FINAL_LOCK_FILE.read_text(encoding="utf-8"))


def run(confirm: str = "", verbose: bool = True) -> dict:
    if confirm != config.FINAL_CONFIRM_PHRASE:
        raise PermissionError("Final test evaluation refused: the confirmation phrase is missing or wrong "
                              "(students' confirmation at the M7 checkpoint).")
    if config.FINAL_LOCK_FILE.exists():
        raise RuntimeError(f"Final test evaluation already run (see {config.FINAL_LOCK_FILE.name}); "
                           "the test set is evaluated only once. Use load_results().")
    require_frozen()

    started = datetime.now().isoformat(timespec="seconds")
    config.FINAL_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.FINAL_LOCK_FILE.write_text(json.dumps({"status": "started", "started": started}), encoding="utf-8")

    # 1. fit on the full training set (the test set is not read yet)
    train = load_train()
    reg = fit_final_regressor(train)
    clf, n_rounds = fit_final_classifier(train)
    if verbose:
        print(f"models fitted on {len(train):,} training rows (classifier boosting rounds: {n_rounds})")

    # 2. the one and only read of the test set
    test = pd.read_parquet(config.TEST_FILE)
    X_te, y_te, g_te = get_xy(test)
    yb_te = (y_te >= config.OUTSTANDING_THRESHOLD).astype(int).to_numpy()
    pred = reg.predict(X_te)
    proba = clf.predict_proba(X_te)[:, 1]
    y_np, g_np, thr = y_te.to_numpy(), g_te.to_numpy(), config.FINAL_THRESHOLD

    reg_m = _reg_metrics(y_np, pred)
    reg_ci = _bootstrap(_reg_metrics, g_np, y_np, pred)
    bin_m = _bin_metrics(yb_te, proba, thr)
    bin_ci = _bootstrap(lambda yy, pp: _bin_metrics(yy, pp, thr), g_np, yb_te, proba)
    bin_05 = _bin_metrics(yb_te, proba, 0.5)

    reg_tab = pd.DataFrame([{"metric": k, "test": v, "95% CI low": reg_ci[k][0], "95% CI high": reg_ci[k][1]}
                            for k, v in reg_m.items()])
    bin_tab = pd.DataFrame([{"metric": k, f"test (threshold {thr})": v, "95% CI low": bin_ci[k][0],
                             "95% CI high": bin_ci[k][1], "test (threshold 0.5, reference)": bin_05[k]}
                            for k, v in bin_m.items()])
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    reg_tab.to_csv(config.TABLES_DIR / "m7_test_regression.csv", index=False)
    bin_tab.to_csv(config.TABLES_DIR / "m7_test_binary.csv", index=False)

    # 3. save the models (git-ignored) and the metadata used by the API
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(reg, config.MODELS_DIR / "final_regressor.joblib")
    joblib.dump(clf, config.MODELS_DIR / "final_classifier.joblib")
    meta = {"trained_on": "training set only (test used once for evaluation)", "created": started,
            "regressor": config.FINAL_REGRESSOR, "regressor_params": config.FINAL_REGRESSOR_PARAMS,
            "classifier": config.FINAL_CLASSIFIER, "classifier_params": config.FINAL_CLASSIFIER_PARAMS,
            "classifier_boosting_rounds": n_rounds, "threshold": thr,
            "costs": {"FP": config.COST_FP, "FN": config.COST_FN},
            "test_metrics": {**reg_m, **{f"binary {k}": v for k, v in bin_m.items()}},
            "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "lightgbm": lightgbm.__version__},
            "reference": _reference_stats(train)}
    (config.MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")

    result = {"status": "done", "started": started, "finished": datetime.now().isoformat(timespec="seconds"),
              "n_test": int(len(test)), "threshold": thr, "regression": reg_m, "binary": bin_m,
              "binary_at_0.5": bin_05}
    config.FINAL_LOCK_FILE.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    if verbose:
        print(reg_tab.round(4).to_string(index=False)); print(bin_tab.round(4).to_string(index=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--confirm", default="", help="exact confirmation phrase (see src/config.py)")
    run(parser.parse_args().confirm)
