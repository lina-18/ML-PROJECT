# Milestone 7 — SHAP, fairness, final test evaluation, API, monitoring

**DRAFT — to be reviewed by the students**

Notebook: `notebooks/07_interpretation_fairness_final.ipynb` (sections 1–3 executed 2026-12-08, 09:54–10:04, then re-run in full 10:35–10:50 after adding section 1.1). It stopped at the CHECKPOINT: `RUN_FINAL_TEST = False`.

**Test set status: READ ONCE, on 2026-12-08 at 13:51–13:55**, with `python -m src.final_evaluation --confirm "..."`. The run was confirmed by the students and used the frozen configuration, with no model changed. `results/final_evaluation_lock.json` has status `done`, and any later call is refused. Notebook 07 was then re-run: it reloads these results from the lock and does not read the test set again.

## Decisions made
- **Frozen configuration (from M5, students), in `src/config.py`:**
  - Regressor: LightGBM with the tuned hyper-parameters (CV MAE 1.582 ± 0.010; nested 1.583 ± 0.010).
  - Classifier: LightGBM without class weighting, threshold 0.67; costs c_FP = 2, c_FN = 1.
- **SHAP.**
  - Section 1: `TreeExplainer` on the final regressor fitted on the full training set, applied to 5,000 training wines (seed 42). These rows are in-sample. For the global ranking, the transformed features are summed back to their raw column.
  - **Section 1.1, added at the students' request (2026-12-08):** out-of-fold SHAP. In each GroupKFold fold, the frozen regressor is fitted on the other 4 folds and explains 1,000 held-out wines (5,000 in total). Importance is computed per fold, then averaged ± std.
- **Fairness.**
  - Computed on out-of-fold predictions (training set, same folds as in M5).
  - Groups fixed before the run: country (top 8 + Other); price tier (< 15, 15–30, 30–60, 60–100, ≥ 100 USD, missing); taster (pseudonymised; tasters with fewer than 500 reviews grouped; missing kept as its own group).
  - Metrics: mean error with 95 % CI and MAE for the score; recall, false-positive rate (FPR) and precision at threshold 0.67 for the binary task.
- **One-shot test guard (`src/final_evaluation.py`).**
  - It requires the exact confirmation phrase.
  - It writes a lock file *before* reading the test set, and refuses to run if the lock exists.
  - Its results are aggregates only, with no row-level test data. Models are saved to `models/` (git-ignored).
- **API (`api/main.py`).**
  - FastAPI with `/predict` and `/health`.
  - The input contains pre-review fields only: `description`, `taster_name` and any other field are rejected (HTTP 422).
  - The API returns warnings for a missing price, a price outside the training range, or an unseen country, variety or winery.
  - Tested in `tests/test_api.py` with small models fitted on training rows.

- **After the test (students, 2026-12-08):**
  - **API = the evaluated models, with no retraining.** In real production, the frozen pipeline (same features, hyper-parameters and threshold, with no re-tuning) would be refitted on train + test and then monitored. This is stated in notebook 07, section 5, "Deployment".
  - **No price-tier-specific thresholds.** The test set has been opened, so no new modelling decision is taken. This is listed as future work in notebook 07, section 6 ("Limitations and recommendations"). It is based on the bias analysis by price tier: recall is 0.02 under $15 and 0.97 at $100 and above.

## Expected results, recorded BEFORE the test evaluation (students' request, 2026-12-08)

The following figures come from the training set only (`m5_comparison.csv`, `m5_binary_comparison.csv`, `m5_classifier_choice.csv`). They were written down **before** the test set was read, so that the test results can be compared with them without any adjustment afterwards.

**Regression: tuned LightGBM**, GroupKFold(5) by title, mean ± std over the 5 folds.

| metric | CV (best of the search) | nested CV (unbiased) |
|---|---|---|
| MAE | **1.582 ± 0.010** | **1.583 ± 0.010** |
| RMSE | 2.023 ± 0.007 | 2.023 ± 0.008 |
| R² | 0.573 ± 0.002 | 0.573 ± 0.002 |
| Spearman | 0.751 ± 0.001 | 0.751 ± 0.001 |

**Binary task (≥ 90): unweighted LightGBM, threshold 0.67, c_FP = 2, c_FN = 1**, StratifiedGroupKFold(5).

| metric | CV |
|---|---|
| PR-AUC | **0.812 ± 0.004** |
| ROC-AUC | 0.875 ± 0.003 |
| expected cost per wine at threshold 0.67 (per fold) | **0.2605 ± 0.0036** |
| expected cost, threshold chosen on the other folds | 0.2613 ± 0.0028 |
| precision / recall at 0.67 (pooled out-of-fold) | 0.829 / 0.537 (so F1 ≈ 0.652) |
| reference: cost of "flag nothing" | 0.381 |

**How to read the test results.**
- The test set (23,972 rows) is about the size of one CV fold (≈ 19,000 rows), so the fold-to-fold std is a fair guide to sampling variation.
- A test MAE within about **1.56–1.60** (CV mean ± 2 std) and a test cost within about **0.253–0.268** would be consistent with the CV estimates.
- Values clearly outside these ranges would point to a difference between the training and test distributions, or to optimism in the CV. They would be **reported as they are**, without changing any model.

## Final test results (one-shot, 2026-12-08)

The models were fitted on the full training set (96,016 rows; the classifier used 557 boosting rounds, from early stopping on an inner split of the training set). They were evaluated once on the test set (23,972 rows). The 95 % CIs come from a bootstrap over titles (1,000 resamples).

**Regression: tuned LightGBM**

| metric | CV (expected, recorded before the test) | test | test 95 % CI |
|---|---|---|---|
| MAE | 1.582 ± 0.010 (nested 1.583 ± 0.010) | **1.580** | 1.563–1.596 |
| RMSE | 2.023 ± 0.007 | 2.019 | 2.000–2.039 |
| R² | 0.573 ± 0.002 | 0.572 | 0.563–0.580 |
| Spearman | 0.751 ± 0.001 | 0.750 | 0.744–0.757 |

**Binary task (≥ 90): unweighted LightGBM, threshold 0.67**

| metric | CV (expected) | test | test 95 % CI |
|---|---|---|---|
| PR-AUC | 0.812 ± 0.004 | **0.807** | 0.799–0.815 |
| ROC-AUC | 0.875 ± 0.003 | 0.874 | 0.870–0.879 |
| expected cost per wine | 0.2605 ± 0.0036 (held-out threshold 0.2613 ± 0.0028) | **0.2626** | 0.256–0.270 |
| precision | 0.829 | 0.823 | 0.812–0.832 |
| recall | 0.537 | 0.532 | 0.522–0.543 |
| F1 | 0.652 | 0.646 | 0.637–0.655 |

Reference on the test set, at threshold 0.5: cost 0.293, precision 0.745, recall 0.703. The cost-based threshold lowers the expected cost by about 10 %, as intended.

**Reading.**
- Every test value falls inside the range written down before the test was read: MAE 1.56–1.60 and cost 0.253–0.268. Each CV mean also falls inside the corresponding test CI.
- The CV estimates were therefore not optimistic. There is no sign of a shift between the training and test distributions, and the grouped split by title worked as intended.
- PR-AUC is 0.005 lower on the test set, which is about 1.2 CV std. Its CI includes the CV value, so this is compatible with sampling variation.
- The models were not changed after the test.

Tables:
- `results/tables/m7_test_regression.csv`
- `results/tables/m7_test_binary.csv`

Saved models (git-ignored):
- `models/final_regressor.joblib`
- `models/final_classifier.joblib`
- `models/metadata.json`

## Results (training set, out-of-fold)
- **SHAP importance (mean |SHAP|, points):**

  | column | mean \|SHAP\| | share |
  |---|---|---|
  | price | 0.93 | 29 % |
  | winery | 0.89 | 27 % |
  | vintage | 0.31 | |
  | designation | 0.30 | |
  | others | 0.12–0.22 each | |

  The ranking matches the M4 permutation importance.
  - Price acts almost linearly on log price, about +0.85 points per doubling.
  - The effect of wine age probably mixes in the review date, because age is computed from 2017.
- **Fairness, regression.**
  - No systematic bias by country (mean error −0.03 to +0.06) or by price tier (0.00 to +0.06).
  - MAE varies: 1.36 for Italy and Austria vs 1.75 for the US and Argentina.
  - **Bias by critic:** −0.26 to +0.19 points (e.g. Taster_H −0.26 ± 0.08, Taster_Q +0.18 ± 0.05). The taster is not a model input, so this cannot be corrected before the review.
- **Fairness, binary task.**
  - Recall and FPR follow price: under $15, recall 0.02 and FPR 0.00; at $100 and above, recall 0.97 and FPR 0.79.
  - Precision stays between 0.76 and 0.91 in every tier.
  - The classifier almost never flags the rare inexpensive 90+ wines.
- **Monitoring plan:** written in notebook section 3. It covers input drift (PSI on price, origin mix, unseen wineries, Isolation Forest score from M6), output drift, delayed performance by group, binary cost, and yearly retraining.

Figures:
- `m7_shap_beeswarm.png`
- `m7_shap_dependence.png`
- `m7_fairness.png`

Tables:
- `m7_shap_importance.csv`
- `m7_fairness_by_group.csv`
- `m7_fairness_summary.csv`

## Problems encountered
- **SHAP was in-sample.** The students asked to check that SHAP and the bias analyses use out-of-fold predictions.
  - The fairness analysis was already out-of-fold. Its OOF MAE (1.5816) and cost (0.2605) reproduce M5 exactly.
  - SHAP was not: it explained the final model on rows it had seen. Section 1.1 adds out-of-fold SHAP; the in-sample version is kept for comparison.
  - Result: the two rankings agree (Spearman 0.97, same top 3: price 0.98, winery 0.86, vintage 0.33 OOF). Only designation is larger in-sample (0.30 vs 0.23), a mild sign of over-fitting on this target-encoded column.
  - The notebook was re-run in full, still stopping at the checkpoint. The figure is `m7_shap_insample_vs_oof.png` and the table `m7_shap_importance_oof.csv`.
- **One sentence of the monitoring plan corrected after the run.** It was written before the run and said that section 2 shows extreme scores being under-estimated. Section 2 does not measure that, so the sentence was rewritten without that claim. It is a markdown change only.
- **Cosmetic issue in `m7_fairness.png`.** The x-axis labels of the top row overlap the titles of the bottom row. Not worth a re-run.

## Open questions
1. ~~**For the students (CHECKPOINT):** confirm running the one-shot final test evaluation.~~ Confirmed and run on 2026-12-08.
2. ~~**For the students (after the test):** refit on train + test for the API? Use price-tier thresholds?~~ **Decided on 2026-12-08:** keep the evaluated models, with no retraining (a refit on train + test is mentioned for real production). No price-tier thresholds; they are future work (see Decisions).
3. **For the instructor:** is a fairness analysis by critic meaningful when the critic is not a model input? It describes a limitation rather than a bias the model could avoid.
