# Milestone 2 — Data preparation

**DRAFT — to be reviewed by the students**

## Checkpoint decisions (taken by the students, 2026-11-26)
1. **Price imputation: country median.** Fitted inside the pipeline on training folds only, with a fallback to the global median for rare or unseen countries, and a missing indicator (`price_missing`, add_indicator equivalent). Selection rule: the simplest method whose CV MAE is within one standard deviation of the best. All three strategies are within that band (1.717–1.718 ± 0.007); iterative is the most complex and 5× slower. For boosting models (M4), also compare with **native NaN handling**.
2. **Encoding: hybrid.** One-hot (`min_frequency=200`) for `country`; `TargetEncoder` for `winery`, `designation`, `region_1`, `province`, `variety`. The one-hot-everywhere result (MAE 1.767 vs 1.718) is kept as evidence for the report.
3. **Price errors: set to NaN; rows not deleted; split unchanged.**
   - *Rule 1 (generic, all data, in `clean_basic`):* if price equals the vintage year, price → NaN. It catches **1 row** in the whole dataset (*Blair 2013 Roger Rose Vineyard Chardonnay*, $2,013, in the training set).
   - *Rule 2 (manual, training set only, in `make_split`):* `record_id` 80290, *Château les Ormes Sorbet 2013 Médoc*, $3,300 with 88 points, price → NaN. The reason is documented in `MANUAL_PRICE_FIXES_TRAIN` in `src/data.py`. The test set was not searched for similar cases.
   - All other expensive wines are kept as genuine prices (incl. the doubtful *Emmerich Knoll 2013 Loibenberg Smaragd*, $1,100).
   - **Split verified unchanged** after regenerating the parquet files: same row counts (96,016 / 23,972) and the same fingerprint (hash of title + points) for both sides. Only 2 price cells in train changed. To compute the fingerprint, the agent read the titles and points of `test.parquet` once; no modelling or evaluation was done on it.
   - The original CSV row number is now kept as `record_id` (identifier only, not a feature).

## Decisions made
- **Missing-data mechanisms** (training set):
  - `region_2`: structural (92.6 % filled for US, 0 % elsewhere), encoded `"not_applicable"` + flag `region_2_available`.
  - `price` (7.2 %): not MCAR; MAR on country (0.4 % missing in the US vs 14–20 % in Italy, Portugal, Austria, France; logistic pseudo-R² 0.21). Points has only a small effect once country is controlled (OR 1.017 per point). MNAR is plausible for wines reviewed before release but cannot be tested.
  - `designation`: informative missingness (−1 point when missing). `region_1`: structural by country (Austria 100 %). `vintage`: structural (non-vintage products). `taster_name`: not a feature.
- **Categorical imputation:** constant `"missing"` / `"not_applicable"` inside the pipeline.
- **Outliers:** genuine expensive wines are kept (IQR flags 1.0 %, z-score 0.7 %, nearly all real premium wines).
- **Transformation:** `log1p(price)` (skewness 19.2 → 0.68) preferred over Yeo-Johnson (→ 0.02) for interpretability and because it has no fitted parameter. Standardisation for the linear, SVM and k-NN families only.
- **Engineered features:** `wine_age`, `is_non_vintage`, `log_rel_price_country` (fitted on training folds), `is_blend`, `has_designation`, `region_2_available`, `price_missing`.
- **Pipeline:** `build_preprocessor(model_family, price_strategy, encoding, task)` in `src/pipeline.py`. Country one-hot with `min_frequency=200` and `handle_unknown="infrequent_if_exist"`; TargetEncoder (cross-fitted) for province, region_1, variety, winery, designation. Fold test `tests/test_pipeline.py` passes for 6 variants, including unseen categories and impossible values.
- **CV comparison** (Ridge α=1, GroupKFold(5), MAE mean ± std):
  - Dummy (mean): 2.538 ± 0.009
  - Price imputation: median 1.718 ± 0.007, country_median 1.718 ± 0.007, iterative 1.717 ± 0.007. Iterative is better in 5/5 folds but only by 0.0011 points, at 5× the fit time.
  - Encoding: TargetEncoder 1.718 ± 0.007 (46 features) vs one-hot + rare grouping 1.767 ± 0.011 (~415 features). Target encoding is better in every fold by 0.043–0.054.
- **Feature selection:** Lasso, α by grouped CV with the one-standard-error rule → α = 0.01. Keeps 17/46 features and drops all country and region_2 dummies, which are redundant with the target-encoded province and region_1. CV impact: 1.721 vs 1.718 (within noise). Suggestion: keep all features in the shared preprocessor.

## Problems encountered
- Two clear price errors: *Château les Ormes Sorbet 2013* at $3,300 (88 pts) and *Blair 2013 Roger Rose Chardonnay* at $2,013 (price = vintage). One doubtful case: *Emmerich Knoll 2013 Loibenberg Smaragd* at $1,100. Correction waits for the students' decision.
- `TargetEncoder.random_state` is deprecated in scikit-learn 1.9; replaced by an explicit seeded `KFold` / `StratifiedKFold` passed as `cv`.
- The TargetEncoder's internal cross-fitting is not grouped by title (only 0.8 % of titles repeat, so the effect is negligible).
- Full CV run of notebook 02 takes about 6 minutes.

## Open questions for the instructor
- Is it acceptable to correct the two clear price errors in `clean_basic` (set to missing) after the split was frozen? The split itself is unchanged.
- Is the one-standard-error rule an acceptable justification for choosing α in feature selection, or should α simply minimise CV MAE?
- Price imputation makes no measurable difference: should the report present this as a finding (robustness) rather than a choice?
