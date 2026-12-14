# Milestone 3 — Baselines and interpretable models

**DRAFT — to be reviewed by the students**

Notebook: `notebooks/03_baseline_linear_svm_knn.ipynb` (executed 2026-11-27). All results: GroupKFold(5) grouped by `title`, training set only, mean ± std over the 5 folds. The test set was not used.

## Decisions made
- **CV scheme:** `GroupKFold(5)` (deterministic, grouped by title) for regression; `StratifiedGroupKFold(5, shuffle=True, random_state=42)` for the binary task (keeps 38.1 % positives in each fold).
- **Preprocessing:** the M2 defaults (country-median price imputation + indicator, hybrid encoding), via `build_model()` in `src/pipeline.py`. For the binary task the TargetEncoder learns the share of ≥ 90 wines (`task="binary"`).
- **Hyperparameter grids (CV on MAE):** Ridge α ∈ 10⁻²…10⁴; Lasso α ∈ 10⁻⁴…10⁻¹; ElasticNet α × l1_ratio; LinearSVR C ∈ 10⁻³…10; RBF SVR 4 C × 4 γ; k-NN k × weights × metric; logistic C (CV on PR-AUC). Full grids in `results/tables/m3_grid_*.csv`.
- **20k subsample** (brief §4.5) for SVR and k-NN: `stratified_subsample()` on binned points, seed 42. Distribution identical to the full train (mean 88.45, 38.1 % ≥ 90). **Ridge was re-run on the same 20k rows** so the comparison is like-for-like.
- **SVR:** `LinearSVR` for the linear kernel (the kernel `SVR` is O(n²–n³)); RBF `SVR` with ε = 0.5 (scores are integers, so errors below half a point are ignored).

## Results
| Model | Data | MAE | RMSE | R² |
|---|---|---|---|---|
| Dummy (mean) | full | 2.538 ± 0.009 | 3.094 ± 0.010 | 0.000 |
| Dummy (median) | full | 2.515 ± 0.012 | 3.127 ± 0.011 | −0.021 |
| Ridge (α=100) | full | **1.718 ± 0.007** | 2.170 ± 0.007 | 0.508 |
| Lasso (α=0.0003) | full | 1.718 ± 0.007 | 2.170 ± 0.007 | 0.508 |
| ElasticNet (α=0.001, l1=0.1) | full | 1.718 ± 0.007 | 2.170 ± 0.007 | 0.508 |
| Ridge (α=100) | 20k | 1.795 ± 0.028 | 2.263 ± 0.036 | 0.463 |
| SVR linear (C=10) | 20k | 1.793 ± 0.029 | 2.268 ± 0.038 | 0.461 |
| SVR RBF (C=100, γ=0.01) | 20k | **1.718 ± 0.028** | 2.184 ± 0.035 | 0.500 |
| k-NN (k=30, Manhattan, distance) | 20k | 1.735 ± 0.029 | 2.199 ± 0.038 | 0.493 |

Binary task (≥ 90): logistic regression PR-AUC 0.785 ± 0.005 (ROC-AUC 0.857, F1 0.699); LDA 0.784 ± 0.004; Gaussian NB 0.652 ± 0.012; dummy 0.381.

Key findings:
- The three linear models are indistinguishable; regularisation barely matters (n ≫ p). Linear models are bias-limited.
- On the same 20k rows, RBF SVR and k-NN beat Ridge in **all 5 folds** (−0.077 and −0.060). Non-linearity helps → M4 tree ensembles on the full 96k rows are the natural next step.
- Residuals: unbiased per country (mean residual |·| ≤ 0.04), but MAE ranges from 1.39 (Germany) to 1.93 (Argentina). Breusch–Pagan rejects homoscedasticity (p ≈ 3·10⁻¹¹; small effect, large n).
- k-NN with one-hot encoding (348 dims): MAE 1.848 vs 1.735 with target encoding (42 dims).
- Lasso path: log_price and winery enter first, then region_1, designation, relative price. At the CV-best α, 40/46 features are kept; the one-SE α = 0.01 keeps 17 for +0.005 MAE.

## Problems encountered
- **Runtime:** the RBF SVR grid took 35 min (single fits up to 9 min for C = 100, γ = 1). ElasticNet with α = 10⁻⁴ converges slowly (≈ 150–230 s per fit). The first run of the notebook was lost when the session ended (nbconvert saves only at the end); it was re-run in full, with identical results (deterministic folds and seed).
- **LinearSVR at small C** gives absurd errors (MAE 51 at C = 0.001) because liblinear penalises the intercept; documented, not a bug in our pipeline.
- **Curse-of-dimensionality measure:** the relative contrast (farthest/nearest distance) was *higher* in the one-hot space (50 vs 24), the opposite of the textbook expectation. The MAE degradation is explained instead by sparse binary mismatches dominating the distance. To be discussed carefully in the report.
- Harmless `joblib` resource-tracker `KeyError` messages on Windows in the execution log (no effect on results).
- Small inconsistency to note: the Lasso at α = 0.01 gave MAE 1.721 in M2 and 1.723 in the M3 grid (different grid context / convergence); both are within one standard deviation of the best.

## Open questions for the instructor
1. Is comparing a full-data linear model with a 20k-subsample SVR acceptable if we also report Ridge on the same 20k rows (as done here)?
2. Breusch–Pagan with n = 96k rejects for tiny effects — is reporting it with an effect-size caveat enough, or should we use a robust alternative?
3. For the math section, is the one-standard-error rule acceptable as the α choice to discuss, given that the CV-best α keeps 40/46 features?

## Checkpoint decisions (taken by the students, 2026-11-27)
- **Mathematical section: Lasso.** The draft in `docs/math_section.md` (filled with our regularisation path and α results) is the basis; the students rewrite it in their own words.
- The M3 comparison table is the reference for Milestone 4 (benchmark to beat: MAE 1.718 ± 0.007).
