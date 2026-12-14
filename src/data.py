"""Loading, cleaning, pseudonymisation and train/test split (Milestone 1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src import config


def pseudonymise_tasters(names: pd.Series) -> pd.Series:
    """Replace each distinct taster name by Taster_A, Taster_B, ...

    Names are sorted alphabetically so the mapping is deterministic.
    Missing values stay missing. The mapping is only held in memory and
    is never written to disk.
    """
    distinct = sorted(names.dropna().unique())
    letters = [_letter_code(i) for i in range(len(distinct))]
    mapping = {name: f"Taster_{code}" for name, code in zip(distinct, letters)}
    return names.map(mapping)  # NaN -> NaN


def _letter_code(i: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA, ... (enough for any number of tasters)."""
    code = ""
    i += 1
    while i > 0:
        i, rem = divmod(i - 1, 26)
        code = chr(65 + rem) + code
    return code


def load_raw(path=config.RAW_FILE) -> pd.DataFrame:
    """Read the raw CSV, drop the Twitter handle, pseudonymise taster names."""
    df = pd.read_csv(path, index_col=0)
    df = df.drop(columns=config.DROP_ON_LOAD)
    df[config.TASTER_COL] = pseudonymise_tasters(df[config.TASTER_COL])
    return df


def extract_vintage(title: pd.Series) -> pd.Series:
    """First 4-digit year 19xx/20xx in the title, kept only if in [1900, 2017].

    Non-vintage wines (no year) are legitimately NaN.
    """
    year = title.str.extract(config.VINTAGE_REGEX, expand=False).astype("float")
    valid = year.between(config.VINTAGE_MIN, config.VINTAGE_MAX)
    return year.where(valid, np.nan)


def clean_basic(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Strip whitespace, drop exact duplicates, add vintage, apply price rule 1.

    The original CSV row number is kept as `record_id` (identifier only,
    never a model feature). Duplicates are detected on the data columns,
    and the first occurrence keeps its record_id.
    """
    df = df.copy()
    obj_cols = df.select_dtypes(include=["object", "str"]).columns
    for col in obj_cols:
        df[col] = df[col].str.strip()
        # an empty string after stripping is a missing value
        df[col] = df[col].replace("", np.nan)

    n_before = len(df)
    df = df.drop_duplicates()
    df.index.name = config.ID_COL
    df = df.reset_index()
    n_dropped = n_before - len(df)
    if verbose:
        print(f"Exact duplicate rows removed: {n_dropped:,} "
              f"({n_dropped / n_before:.2%} of {n_before:,})")

    df["vintage"] = extract_vintage(df[config.GROUP_COL])
    df = fix_price_equals_vintage(df, verbose=verbose)
    return df


def fix_price_equals_vintage(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Price rule 1 (generic, applied to all data before the split).

    A price exactly equal to the vintage year (e.g. $2,013 for a 2013 wine)
    is a scraping error: the year was copied into the price field. The price
    is set to missing; the row is kept.
    """
    df = df.copy()
    bad = df["price"].notna() & df["price"].eq(df["vintage"])
    df.loc[bad, "price"] = np.nan
    if verbose:
        print(f"Price rule 1 (price == vintage -> NaN): {bad.sum()} row(s) corrected")
    return df


# Price rule 2 (manual, training set only). Listed by record_id = row number
# of the raw CSV. Each entry must say why the price is a clear error.
MANUAL_PRICE_FIXES_TRAIN = {
    # Château les Ormes Sorbet 2013 (Médoc), 88 points, listed at $3,300.
    # A Médoc Cru Bourgeois of this level sells for a few tens of dollars;
    # $3,300 would make it more expensive than Château Pétrus in this data.
    # Almost certainly a typo. Price set to missing, row kept.
    80290: "Château les Ormes Sorbet 2013 listed at $3,300 (implausible for an 88-pt Médoc Cru Bourgeois)",
}


def apply_manual_price_fixes(train: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Price rule 2: set the listed training-set prices to missing.

    Applied to the training set only (the test set is not searched for
    similar cases, to avoid looking at it before Milestone 7).
    """
    train = train.copy()
    hit = train[config.ID_COL].isin(list(MANUAL_PRICE_FIXES_TRAIN))
    missing_ids = set(MANUAL_PRICE_FIXES_TRAIN) - set(train.loc[hit, config.ID_COL])
    assert not missing_ids, f"record_id(s) not found in the training set: {missing_ids}"
    if verbose:
        for _, row in train.loc[hit].iterrows():
            print(f"Price rule 2: record_id {row[config.ID_COL]} '{row[config.GROUP_COL]}' "
                  f"price {row['price']} -> NaN")
    train.loc[hit, "price"] = np.nan
    return train


def make_split(df: pd.DataFrame, save: bool = True, verbose: bool = True):
    """Grouped 80/20 split by title so that a wine is never on both sides."""
    gss = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SIZE,
                            random_state=config.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=df[config.GROUP_COL]))
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)

    shared = set(train[config.GROUP_COL]) & set(test[config.GROUP_COL])
    assert not shared, f"{len(shared)} titles appear in both train and test"

    # Price rule 2 touches the training set only, after the split
    # (the split depends only on titles, so it is not affected).
    train = apply_manual_price_fixes(train, verbose=verbose)

    if verbose:
        print(f"Train: {len(train):,} rows | Test: {len(test):,} rows "
              f"({len(test) / len(df):.1%})")
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train.to_parquet(config.TRAIN_FILE, index=False)
        test.to_parquet(config.TEST_FILE, index=False)
    return train, test


def load_train() -> pd.DataFrame:
    """The only loader to use from Milestone 2 to Milestone 6."""
    return pd.read_parquet(config.TRAIN_FILE)
