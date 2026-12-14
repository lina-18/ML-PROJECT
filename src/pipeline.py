"""Preprocessing and model pipelines (Milestone 2, extended in later milestones).

Everything that learns from data sits inside the returned Pipeline, so in
cross-validation it is fitted on the training folds only (no leakage).
"""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from catboost import CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src import config
from src.features import PriceTransformer, WineFeatureEngineer

PRICE_INPUT = ["price", "country", "wine_age", "is_blend", "has_designation", "region_2_available"]


def _maybe_scale(steps, scaled):
    return Pipeline(steps + [("scale", StandardScaler())]) if scaled else Pipeline(steps)


def build_preprocessor(model_family: str = "linear",
                       price_strategy: str = config.DEFAULT_PRICE_STRATEGY,
                       encoding: str = config.DEFAULT_ENCODING,
                       task: str = "regression",
                       onehot_min_frequency: int = 20) -> Pipeline:
    """Return the full preprocessing Pipeline.

    model_family : "linear" | "svm" | "knn" (scaled) or "tree" (not scaled)
    price_strategy : "median" | "country_median" | "iterative" | "native" (see PriceTransformer)
    encoding : "target" -> TargetEncoder for high-cardinality columns
               "onehot" -> OneHotEncoder with rare-category grouping
               "native_cat" -> categorical columns kept as strings ("missing" for NaN),
                               output as a DataFrame, for CatBoost's own encoding (M4)
    task : "regression" (target encoder learns mean points) or
           "binary" (learns the share of points >= 90)
    """
    scaled = model_family in config.SCALED_FAMILIES
    if encoding == "native_cat":
        return _native_cat_preprocessor(price_strategy)

    price = _maybe_scale([("price", PriceTransformer(strategy=price_strategy))], scaled)
    age = _maybe_scale([("impute", SimpleImputer(strategy="median"))], scaled)

    country = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(min_frequency=config.COUNTRY_MIN_FREQUENCY,
                                 handle_unknown="infrequent_if_exist", sparse_output=False)),
    ])
    region_2 = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="not_applicable")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    if encoding == "target":
        # TargetEncoder cross-fits internally: in fit_transform, each row's encoding
        # is learned on the other internal folds, so a row never sees its own target.
        if task == "regression":
            target_type = "continuous"
            inner_cv = KFold(5, shuffle=True, random_state=config.RANDOM_STATE)
        else:
            target_type = "binary"
            inner_cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
        high_card = _maybe_scale([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("target", TargetEncoder(target_type=target_type, cv=inner_cv)),
        ], scaled)
    elif encoding == "onehot":
        high_card = Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(min_frequency=onehot_min_frequency,
                                     handle_unknown="infrequent_if_exist")),
        ])
    else:
        raise ValueError(f"Unknown encoding {encoding!r}")

    columns = ColumnTransformer(
        transformers=[
            ("price", price, PRICE_INPUT),
            ("age", age, ["wine_age"]),
            ("flags", "passthrough", config.FLAG_COLS),
            ("country", country, config.LOW_CARD_COLS),
            ("region_2", region_2, config.STRUCTURAL_COLS),
            ("high_card", high_card, config.HIGH_CARD_COLS),
        ],
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )
    return Pipeline([("features", WineFeatureEngineer()), ("columns", columns)])


def _native_cat_preprocessor(price_strategy: str) -> Pipeline:
    """Numeric features as usual (no scaling), categorical columns left as strings.

    CatBoost encodes them itself with ordered target statistics, computed on its
    own training data only, so there is no leakage across CV folds either.
    """
    columns = ColumnTransformer(
        transformers=[
            ("price", PriceTransformer(strategy=price_strategy), PRICE_INPUT),
            ("age", SimpleImputer(strategy="median"), ["wine_age"]),
            ("flags", "passthrough", config.FLAG_COLS),
            ("cat", SimpleImputer(strategy="constant", fill_value="missing"), config.CATEGORICAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", WineFeatureEngineer()), ("columns", columns)]).set_output(transform="pandas")


RS = config.RANDOM_STATE

# name -> (factory, preprocessing family, task)
MODELS = {
    # --- regression (main task)
    "dummy_mean": (lambda **kw: DummyRegressor(strategy="mean", **kw), "linear", "regression"),
    "dummy_median": (lambda **kw: DummyRegressor(strategy="median", **kw), "linear", "regression"),
    "ridge": (lambda **kw: Ridge(**kw), "linear", "regression"),
    "lasso": (lambda **kw: Lasso(random_state=RS, **kw), "linear", "regression"),
    "elasticnet": (lambda **kw: ElasticNet(random_state=RS, **kw), "linear", "regression"),
    "svr_linear": (lambda **kw: LinearSVR(random_state=RS, dual="auto", **kw), "svm", "regression"),
    "svr_rbf": (lambda **kw: SVR(kernel="rbf", cache_size=400, **kw), "svm", "regression"),
    "knn": (lambda **kw: KNeighborsRegressor(**kw), "knn", "regression"),
    # --- trees and ensembles (Milestone 4); "tree" family = no scaling
    "tree": (lambda **kw: DecisionTreeRegressor(random_state=RS, **kw), "tree", "regression"),
    "rf": (lambda **kw: RandomForestRegressor(random_state=RS, n_jobs=-1, **kw), "tree", "regression"),
    "lgbm": (lambda **kw: LGBMRegressor(random_state=RS, n_jobs=-1, verbose=-1, **kw), "tree", "regression"),
    "catboost": (lambda **kw: CatBoostRegressor(random_seed=RS, verbose=0, thread_count=-1,
                                                allow_writing_files=False, **kw), "tree", "regression"),
    "catboost_native": (lambda **kw: CatBoostRegressor(random_seed=RS, verbose=0, thread_count=-1,
                                                       allow_writing_files=False,
                                                       cat_features=config.CATEGORICAL_COLS, **kw),
                        "tree", "regression"),
    # --- binary task (points >= 90)
    "dummy_clf": (lambda **kw: DummyClassifier(strategy="prior", **kw), "linear", "binary"),
    "logreg": (lambda **kw: LogisticRegression(max_iter=2000, random_state=RS, **kw), "linear", "binary"),
    "lda": (lambda **kw: LinearDiscriminantAnalysis(**kw), "linear", "binary"),
    "gnb": (lambda **kw: GaussianNB(**kw), "linear", "binary"),
    "lgbm_clf": (lambda **kw: LGBMClassifier(random_state=RS, n_jobs=-1, verbose=-1, **kw), "tree", "binary"),
}

# Preprocessing defaults that differ from the global ones for a given model.
# Boosting: native NaN handling for price (students' M4 decision, config.BOOSTING_PRICE_STRATEGY).
_BOOST = {"price_strategy": config.BOOSTING_PRICE_STRATEGY}
MODEL_PREP_DEFAULTS = {
    "lgbm": _BOOST,
    "lgbm_clf": _BOOST,
    "catboost": _BOOST,
    "catboost_native": {**_BOOST, "encoding": "native_cat"},
}


def build_model(name: str, preprocessor_kwargs: dict | None = None, **model_params) -> Pipeline:
    """Preprocessor + estimator in one Pipeline."""
    factory, family, task = MODELS[name]
    kwargs = {"model_family": family, "task": task, **MODEL_PREP_DEFAULTS.get(name, {}),
              **(preprocessor_kwargs or {})}
    return Pipeline([
        ("prep", build_preprocessor(**kwargs)),
        ("model", factory(**model_params)),
    ])
