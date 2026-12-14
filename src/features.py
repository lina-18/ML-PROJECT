"""Custom scikit-learn transformers (Milestone 2).

Every transformer that learns something from data (medians, imputation
models) learns it in `fit`, so inside a Pipeline it only sees training folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

from src import config


class WineFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds business-driven features. Stateless: nothing is learned from data.

    - wine_age          = 2017 - vintage (age of the wine when reviewed, approx.)
    - is_non_vintage    = 1 if no vintage in the title (NV Champagne, Port...)
    - is_blend          = 1 if the variety name contains "Blend"
    - has_designation   = 1 if the producer gives a cuvee / vineyard name
    - region_2_available= 1 if region_2 is filled (in practice: US wines)
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["wine_age"] = config.REVIEW_YEAR - X["vintage"]
        X["is_non_vintage"] = X["vintage"].isna().astype(int)
        X["is_blend"] = X["variety"].str.contains("blend", case=False, na=False).astype(int)
        X["has_designation"] = X["designation"].notna().astype(int)
        X["region_2_available"] = X["region_2"].notna().astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else list(config.INPUT_COLS)
        return np.array(base + ["wine_age"] + config.FLAG_COLS, dtype=object)


class PriceTransformer(BaseEstimator, TransformerMixin):
    """Imputes price and builds the price features, all on the log scale.

    Input columns: price, country, then any auxiliary numeric columns
    (used only by the "iterative" strategy).

    strategy:
      - "median":          global median of log price (training data)
      - "country_median":  median log price of the wine's country,
                           global median for unknown / missing country
      - "iterative":       IterativeImputer (BayesianRidge) using the auxiliary
                           columns and one-hot of the top 15 countries
      - "native":          no imputation: missing prices stay NaN (log_price and
                           log_rel_price_country), for gradient boosting libraries
                           that handle NaN natively (Milestone 4 comparison)

    Output (3 columns):
      log_price              log1p(price) after imputation
      log_rel_price_country  log price minus the median log price of the country
                             (> 0 means "expensive for its country")
      price_missing          missing indicator (add_indicator=True equivalent)
    """

    def __init__(self, strategy="median", random_state=config.RANDOM_STATE):
        self.strategy = strategy
        self.random_state = random_state

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _log_price(X):
        return np.log1p(pd.to_numeric(X["price"], errors="coerce").astype(float))

    def _design(self, X, logp):
        aux = X.drop(columns=["price", "country"]).astype(float)
        dummies = pd.DataFrame(
            {f"c_{c}": (X["country"] == c).astype(float).to_numpy() for c in self.top_countries_},
            index=X.index,
        )
        return np.column_stack([logp.to_numpy(), aux.to_numpy(), dummies.to_numpy()])

    # -- sklearn API ---------------------------------------------------
    def fit(self, X, y=None):
        if self.strategy not in {"median", "country_median", "iterative", "native"}:
            raise ValueError(f"Unknown strategy {self.strategy!r}")
        X = pd.DataFrame(X).reset_index(drop=True)
        logp = self._log_price(X)
        self.global_median_ = float(logp.median())
        self.country_median_ = logp.groupby(X["country"]).median()
        if self.strategy == "iterative":
            self.top_countries_ = list(X["country"].value_counts().index[:15])
            self.iterative_ = IterativeImputer(max_iter=10, random_state=self.random_state)
            self.iterative_.fit(self._design(X, logp))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).reset_index(drop=True)
        logp = self._log_price(X)
        missing = logp.isna()
        country_ref = X["country"].map(self.country_median_).astype(float).fillna(self.global_median_)

        if self.strategy == "median":
            fill = pd.Series(self.global_median_, index=X.index)
        elif self.strategy == "country_median":
            fill = country_ref
        elif self.strategy == "native":
            fill = pd.Series(np.nan, index=X.index)
        else:
            fill = pd.Series(self.iterative_.transform(self._design(X, logp))[:, 0], index=X.index)

        logp = logp.where(~missing, fill)
        rel = logp - country_ref
        return np.column_stack([logp, rel, missing.astype(float)])

    def get_feature_names_out(self, input_features=None):
        return np.array(["log_price", "log_rel_price_country", "price_missing"], dtype=object)
