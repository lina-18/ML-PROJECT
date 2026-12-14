"""Global configuration: seed, paths and column lists.

Every notebook and module imports from here so that the seed and the paths
are defined in exactly one place (reproducibility rule of the project).
"""
from pathlib import Path

# Single global seed, passed to every split, CV splitter, model and sampler.
RANDOM_STATE = 42

# ---------------------------------------------------------------- paths
# Project root = parent of src/. Relative to this file, so it works on any machine.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_FILE = RAW_DIR / "winemag-data-130k-v2.csv"
TRAIN_FILE = PROCESSED_DIR / "train.parquet"
TEST_FILE = PROCESSED_DIR / "test.parquet"  # never loaded before Milestone 7

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# ---------------------------------------------------------------- columns
ID_COL = "record_id"          # row number of the raw CSV (identifier, never a feature)
TARGET = "points"
GROUP_COL = "title"           # grouping key for every split / CV
TEXT_COL = "description"      # leakage: only used in Milestone 6
TASTER_COL = "taster_name"    # not a feature: bias analysis only
DROP_ON_LOAD = ["taster_twitter_handle"]  # personal data, no modelling value

CATEGORICAL_COLS = [
    "country", "province", "region_1", "region_2",
    "variety", "winery", "designation",
]
NUMERIC_COLS = ["price", "vintage"]

# Raw columns given to every model pipeline (pre-review information only)
INPUT_COLS = CATEGORICAL_COLS + NUMERIC_COLS

# Encoding groups (Milestone 2)
HIGH_CARD_COLS = ["province", "region_1", "variety", "winery", "designation"]
LOW_CARD_COLS = ["country"]          # one-hot with rare grouping
STRUCTURAL_COLS = ["region_2"]       # only defined for US wines -> "not_applicable"

# Engineered features (Milestone 2, see src/features.py)
REVIEW_YEAR = 2017                   # data scraped in 2017: proxy for review year
FLAG_COLS = ["is_non_vintage", "is_blend", "has_designation", "region_2_available"]
COUNTRY_MIN_FREQUENCY = 200          # countries with fewer reviews -> "infrequent"
SCALED_FAMILIES = {"linear", "svm", "knn"}

# Milestone 2 checkpoint decisions (students, 2026-11-26)
DEFAULT_PRICE_STRATEGY = "country_median"  # + fallback to global median, + price_missing indicator
DEFAULT_ENCODING = "target"                # hybrid: one-hot country, TargetEncoder high-cardinality

# Milestone 4 decision (students, 2026-12-07): gradient boosting (LightGBM, CatBoost) keeps
# missing prices as NaN and handles them natively; all other models keep DEFAULT_PRICE_STRATEGY.
BOOSTING_PRICE_STRATEGY = "native"

# Vintage extraction rule
VINTAGE_REGEX = r"\b((?:19|20)\d{2})\b"
VINTAGE_MIN, VINTAGE_MAX = 1900, 2017   # data scraped in June 2017

# Secondary (binary) task threshold
OUTSTANDING_THRESHOLD = 90

TEST_SIZE = 0.2

# ---------------------------------------------------------------- Milestone 5 decisions, frozen for M7
# Students, M5 checkpoint (2026-12-07): the tuned model with the lowest CV MAE; the M4 stack is kept only
# if it beats it by more than 1 CV std (it does not: m5_stacking_rule.csv).
# Source of the values: results/tables/m5_random_search_lightgbm.csv, best row
# (CV MAE 1.5816 +/- 0.0100, GroupKFold(5) by title). LightGBM keeps missing prices as NaN (M4).
FINAL_REGRESSOR = "lgbm"
FINAL_REGRESSOR_PARAMS = {
    "n_estimators": 1626, "learning_rate": 0.011667435253419282, "num_leaves": 140,
    "min_child_samples": 133, "subsample": 0.9928252270553004, "subsample_freq": 1,
    "colsample_bytree": 0.701607413937317, "reg_lambda": 0.09074256288983863,
    "reg_alpha": 0.003798214508453258,
}

# Binary task (>= 90). Costs decided by the students (2026-12-07): a false positive costs 2x a false negative.
COST_FP, COST_FN = 2, 1
# Students' decision (2026-12-08), notebook 05 section 5.3: LightGBM WITHOUT class weighting (calibrated,
# ECE 0.005), threshold 0.67 = cost theory c_FP / (c_FP + c_FN) = 2/3. The balanced model was not cheaper by
# more than 1 CV std (gain +0.0002 vs 0.0028; m5_classifier_choice.csv).
FINAL_CLASSIFIER = "lgbm_clf"
FINAL_CLASSIFIER_PARAMS = {"class_weight": None}
FINAL_THRESHOLD = 0.67

# One-shot guard for the final test evaluation (src/final_evaluation.py)
FINAL_LOCK_FILE = RESULTS_DIR / "final_evaluation_lock.json"
FINAL_CONFIRM_PHRASE = "I confirm the one-shot final test evaluation"
