# Milestone 4 — Trees and ensembles

**DRAFT — to be reviewed by the students**

Notebook: `notebooks/04_trees_ensembles.ipynb` (executed 2026-12-07, about 80 min).

Evaluation protocol:
- All results come from GroupKFold(5) grouped by `title`, using the same deterministic folds as M3, so model comparisons are paired.
- Only the training set is used. Results are reported as mean ± std over the 5 folds.
- The test set was not used.

## Decisions made
- **Price handling for boosting (students, 2026-12-07).**
  - LightGBM and CatBoost receive price with NaN kept (`config.BOOSTING_PRICE_STRATEGY = "native"`, new `PriceTransformer` strategy). The missing indicator is still added.
  - All other models keep country-median imputation.
  - The CV comparison of both options is reported as a robustness check: `m4_boosting_price_imputation.csv`.
- **Early stopping without leakage.**
  - Inside each outer training fold, an inner GroupShuffleSplit (10 % of titles) is used for early stopping, with 100 rounds of patience. The outer validation fold is never used for it.
  - Code: `fit_with_early_stopping` and `cv_early_stopping` in `src/evaluation.py`.
- **Pruned tree.** ccp_alpha is chosen by grouped CV with the one-SE rule, giving α = 0.001.
- **Random forest.**
  - Small grid of 4 settings, 200 trees each. Best setting: max_features = 0.33, min_samples_leaf = 1.
  - Feature importance is reported as MDI vs permutation importance (on a held-out grouped fold), aggregated to raw columns.
- **CatBoost variants.** Two variants were run: the shared preprocessor (target encoding), and CatBoost's own categorical handling (`encoding="native_cat"`, new in `src/pipeline.py`).
- **Stacking (students, 2026-12-07).**
  - Setup:
    - Out-of-fold (OOF) predictions with GroupKFold by title, at two levels (`src/stacking.py`).
    - Base models: ElasticNet, random forest and LightGBM. Meta-learner: Ridge.
  - Rule: the stack is selected only if it beats the best single model by more than one CV std.

## Results
| Model | MAE | RMSE | R² | Δ MAE vs Ridge (paired) |
|---|---|---|---|---|
| Stacking (EN + RF + LGBM → Ridge) | **1.585 ± 0.010** | 2.027 | 0.571 | −0.133 (5/5) |
| LightGBM (price: native NaN) | **1.593 ± 0.009** | 2.037 | 0.566 | −0.125 (5/5) |
| LightGBM (price: country median), robustness | 1.594 ± 0.012 | 2.038 | 0.566 | −0.124 (5/5) |
| CatBoost, native categoricals | 1.595 ± 0.007 | 2.034 | 0.568 | −0.123 (5/5) |
| CatBoost (price: country median), robustness | 1.595 ± 0.010 | 2.036 | 0.567 | −0.123 (5/5) |
| CatBoost (price: native NaN) | 1.597 ± 0.012 | 2.038 | 0.566 | −0.122 (5/5) |
| Random forest (200 trees, mf = 0.33) | 1.610 ± 0.011 | 2.059 | 0.557 | −0.109 (5/5) |
| Decision tree, pruned (α = 0.001, 285 leaves) | 1.709 ± 0.009 | — | — | −0.010 (5/5) |
| Ridge (α = 100), M3 reference | 1.718 ± 0.007 | 2.170 | 0.508 | 0 |
| Decision tree, unpruned | 2.265 ± 0.009 | — | — | +0.547 |
| Dummy (mean) | 2.538 ± 0.009 | 3.094 | 0.000 | +0.820 |

Binary task (≥ 90):

| Model | PR-AUC | ROC-AUC | F1 at 0.5 |
|---|---|---|---|
| LightGBM classifier | **0.812 ± 0.004** | 0.875 | 0.728 |
| Logistic regression (M3) | 0.785 ± 0.005 | 0.857 | 0.699 |

Key findings:
- **Ensembles beat the linear reference clearly.** Boosting improves on Ridge by about 0.12 MAE points in every fold, and R² rises from 0.51 to 0.57. Within the boosting family, the differences (≤ 0.004) are smaller than the fold std.
- **The price handling choice barely matters for boosting.** Native NaN minus country median is −0.001 for LightGBM (3/5 folds better) and +0.002 for CatBoost (1/5), both below the paired std of about 0.003.
- **The stack is not selected.** It gains 0.008 over LightGBM and is better in 5/5 folds, but the threshold is 1 std = 0.0092. In the meta-learner, ElasticNet gets a weight of about −0.02 (effectively unused), RF about 0.39 and LightGBM about 0.63, stable across folds.
- **OOB is optimistic for duplicate titles.** For titles with ≥ 2 rows, the OOB MAE is 0.083 points lower than the grouped CV MAE. This confirms the need to group by title.
- **MDI vs permutation importance.**
  - Both methods put price and winery far ahead of the other features.
  - MDI over-ranks region_1, designation and variety, and under-ranks vintage and country (bias described by Strobl et al., 2007).
- **CatBoost with native categoricals** is no better on average (1.595) but costs about 13× more time per fold (271 s vs 21 s).

Figures:
- `m4_tree_pruning_curve.png`
- `m4_tree_top_levels.png`
- `m4_rf_importance_mdi_vs_permutation.png`
- `m4_mae_comparison.png`

Tables: `results/tables/m4_*.csv`.

## Problems encountered
- **First full run stopped and restarted.** The first run started before the students' boosting decision was coded (old price defaults). It was stopped and the notebook was re-run from scratch, so no result from the stopped run was kept.
- **CatBoost and `sklearn.clone`.** `clone` fails on CatBoost when `cat_features` is set, so the model is copied with `copy.deepcopy` instead. This has no effect on results.
- **LightGBM 4.7 API change.** `eval_set` is deprecated, so `eval_X` / `eval_y` are used.
- **The tree's "train MAE" is not close to 0.** This holds even for the unpruned tree. TargetEncoder cross-fits during `fit_transform`, but `predict` uses the full-data encodings. The train curve is only meaningful for its shape. The validation curve is unaffected.
- **Dry runs overwrote outputs temporarily.** Small-sample dry runs overwrote `m4_*` files; the full run overwrote them again. The files now in `results/` all come from the full run (timestamps 2026-12-07 11:38–12:41).

## Open questions for the instructor
1. **Stacking rule.** The rule compares the gain with the *unpaired* fold std of the best model. That std mostly reflects how hard each fold is, which affects both models alike. A paired criterion (std of the fold differences) would probably call the 0.008 gain significant. Should we keep the rule as decided before seeing the results? The agent recommends keeping it, to avoid choosing the rule after the fact.
2. **CatBoost native categoricals.** Is it acceptable to drop them for cost reasons (13× slower for no gain in mean MAE)?
3. **Permutation importance on one fold.** It was computed on a single grouped fold for time reasons. Is that sufficient, given that SHAP on the final model comes in M7?
