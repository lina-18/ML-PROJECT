# CLAUDE.md — Agent instructions (copy of "AI Agent Brief — Wine critic score prediction")

The full brief is `AI_Agent_Brief_Wine_Project.pdf` (provided by the instructor). This file restates it so the agent reads it automatically every session.

## 1. Role and ground rules
- The students are the authors; the agent is an assistant.
- Work **one milestone at a time**. Do not start the next until the students say so.
- Stop at every **CHECKPOINT** and ask the question written there. Never decide on the students' behalf.
- Every notebook cell that makes a modelling decision gets a markdown cell above it: *what* and *why*.
- Reproducibility: single seed `RANDOM_STATE = 42` in `src/config.py`, passed everywhere. Relative paths only (`pathlib` from project root).
- **Never use the test set before Milestone 7.** Final test evaluation happens exactly once.
- **No leakage**: every transformation that learns from data lives in a scikit-learn `Pipeline` / `ColumnTransformer`, fitted on training folds only.
- Allowed libraries: pandas, numpy, scipy, matplotlib, seaborn, scikit-learn (≥1.4), statsmodels, xgboost, lightgbm, catboost, shap, joblib, fastapi, uvicorn, pydantic, jupyter, pyarrow. No deep learning. Ask before adding any other library.
- No plagiarism: no Kaggle code. Published ideas go in `docs/references.md` with the link.
- Git: never `git commit` / `git push` unless asked; suggest a commit message instead.
- Never commit data. `data/` and `models/` are in `.gitignore`.
- After each session append to `docs/ai_usage_log.md` (date, tool, what was done, files touched).
- Be honest: no tuning on test, no cherry-picking folds/seeds, report mean ± std over CV folds.

## 2. Project context
- Business question: estimate a wine's expected critic score from pre-review information (origin, variety, winery, vintage, price) for wine buyers (importer / retailer).
- Data: Kaggle `zynicide/wine-reviews`, `winemag-data-130k-v2.csv` (129,971 × 14), WineEnthusiast, scraped June 2017 by Zack Thoutt. Licence CC BY-NC-SA 4.0.
- Unit: one review of one wine. Main task: regression on `points` (80–100, truncated). Secondary: `points ≥ 90` (confirmed or dropped at M1 checkpoint).
- Main metric MAE; secondary RMSE, R², Spearman; binary: PR-AUC, F1, recall at threshold.
- Columns: index → drop (`index_col=0`); country, province, region_1, region_2 → categorical (region_2 structural NaN outside US); variety, winery, designation → high-cardinality categorical; price → numeric (heavy tail, NaN); title → vintage extraction + grouping key (not a feature); points → target; description → **excluded from main model** (leakage), only M6; taster_name → pseudonymised, excluded, bias analysis only; taster_twitter_handle → delete on load.

## 3. Repository structure
See the brief section 3: `src/{config,data,features,pipeline,evaluation,final_evaluation}.py`, `notebooks/01…07`, `api/main.py`, `results/{figures,tables}`, `docs/{logs,ai_usage_log.md,references.md,math_section.md}`, `run_all.py` (executes notebooks in order with `jupyter nbconvert --to notebook --execute --inplace`).

## 4. Dataset-specific rules
- 4.1 `description` is leakage: never used (nor anything derived) in the main model. M6 trains a text-only model on purpose to quantify the leakage.
- 4.2 `taster_name` excluded from main model; pseudonymised to Taster_A, Taster_B… (alphabetical), missing stays missing, mapping never saved.
- 4.3 Drop exact duplicates before splitting (report count). All splits/CV grouped by `title` (GroupShuffleSplit, GroupKFold, StratifiedGroupKFold).
- 4.4 Price is legitimate; limitation: scraped at review time. Price-statistic features via transformers fitted on train only.
- 4.5 Kernel SVM and k-NN: stratified (binned points) subsample of 20,000 training rows with RANDOM_STATE. All other models: full train.

## 5. Deliverables at every milestone
Executed notebook; `docs/logs/milestone_N.md` (Decisions made / Problems encountered / Open questions for the instructor, marked "DRAFT — to be reviewed by the students"); figures in `results/figures/`, tables in `results/tables/` with explicit names (e.g. `m1_points_distribution.png`); a summary message to the students.

## 6. Milestones
- **M1** Scoping & statistical EDA — load_raw, clean_basic, make_split (GroupShuffleSplit 0.2, seed 42), EDA on train only, 4 tests (Spearman price/points; KW countries + ε²; χ² country vs ≥90 + Cramér's V; KW tasters + pairwise). Power discussion. **CHECKPOINT**: keep binary task? freeze seed/split? → **DONE (2026-11-26): binary task (≥ 90) KEPT; seed 42 and split FROZEN.**
- **M2** Preparation — missing-data mechanisms; imputation comparison (median / median-by-country / IterativeImputer, add_indicator); outliers; log1p/Yeo-Johnson; encoding (OHE min_frequency for country, TargetEncoder for high-cardinality, compare with OHE+rare); feature engineering (vintage, age, NV flag, relative price, is_blend, has_designation, region_2 flag); build_preprocessor(model_family) + fold test; feature selection. **CHECKPOINT**: which imputation and encoding? → **DONE (2026-11-26): price = country median (fallback global median, + missing indicator); encoding = hybrid (one-hot country, TargetEncoder high-cardinality); price errors set to NaN (rule 1 generic price==vintage; rule 2 manual train-only record_id 80290). Defaults in `src/config.py`.**
- **M3** Baselines — GroupKFold(5); Dummy; Ridge/Lasso/ElasticNet + residual diagnostics; (logistic + LDA/NB if binary kept); SVR linear/RBF on 20k with C×gamma heatmap; k-NN curve; math section draft (Lasso). **CHECKPOINT**: M3 table; Lasso or SVM for the math section? → **DONE (2026-11-27): M3 table accepted as reference for M4; math section = Lasso.**
- **M4** Trees & ensembles — pruned tree (ccp_alpha); RF OOB vs CV, MDI vs permutation; LightGBM + CatBoost (early stopping on inner split only); **for boosting, also compare country-median price imputation with native NaN handling (students' M2 decision)**; optional OOF stacking. → **Decisions (students, 2026-12-07): boosting (LightGBM/CatBoost) uses native NaN for price (`config.BOOSTING_PRICE_STRATEGY`), all other models keep country-median imputation; the CV comparison of both options is reported as a robustness check. Stacking DONE: OOF, GroupKFold by title, ElasticNet + RF + LightGBM, Ridge meta-learner; selected only if it beats the best single model by > 1 CV std.** → **EXECUTED (2026-12-07): best single = LightGBM native NaN 1.593 ± 0.009; stack 1.585 (gain 0.008 < 0.0092) → NOT selected.**
- **M5** Evaluation & selection — metric justification; RandomizedSearchCV (n_iter ≥ 40, GroupKFold) on ≥ 2 models; nested CV (5 outer / 3 inner); binary: StratifiedGroupKFold, class_weight, threshold tuning, cost matrix; `m5_comparison.csv` + bar chart. **Plan decided by the students (2026-12-07): final comparison table with all model families (mean ± std; SVR/k-NN marked as 20k subsample); RandomizedSearchCV on LightGBM and ElasticNet; nested CV on the selected model only.** **CHECKPOINT**: which model, cost assumptions? → **DONE (2026-12-07): model = tuned model with lowest CV MAE (the one run in nested CV); M4 stack kept only if it beats it by > 1 CV std (simplicity rule). Costs C_FP = 2, C_FN = 1; threshold minimises expected cost on OOF probabilities after a calibration check; sensitivity for FP:FN ratios 1:1, 2:1, 3:1.** → **nb05 EXECUTED (2026-12-07 17:04, no error). Selected: LightGBM tuned (CV 1.5816 ± 0.0100, nested 1.5828 ± 0.0096); stack not kept (0/5 folds). DECIDED 2026-12-08: unweighted LightGBM, threshold 0.67 (nb05 section 5.3; config frozen). Former question: which classifier to freeze — nb05 picked LightGBM `class_weight="balanced"` (best PR-AUC 0.813 by 0.001, but miscalibrated, ECE 0.060, threshold 0.76) vs LightGBM unweighted (PR-AUC 0.812, ECE 0.005, threshold 0.67 = theory, same expected cost 0.2605 vs 0.2606; held-out 0.2613 ± 0.0028). Then fill FINAL_CLASSIFIER*/FINAL_THRESHOLD in config. M5 interpretations + log DONE (2026-12-08); stacking family label fixed. M6 EXECUTED 2026-12-08 (no error; interpretations + log done); M7 prepared (src/final_model.py, src/final_evaluation.py, api/, tests/test_api.py, notebook 07), not executed.**
- **M6** Text TF-IDF (train folds only): clustering (KMeans/NMF, silhouette/elbow), leakage experiment (Ridge on TF-IDF); plus one of SVD/PCA 2-D or Isolation Forest (ask students). → **Students' choice (2026-12-07): Isolation Forest.**
- **M7** SHAP; fairness on OOF predictions (country, price tier, taster); `src/final_evaluation.py` one-shot with guard; joblib + FastAPI `/predict`; monitoring plan. **CHECKPOINT**: confirm running final test evaluation. → **nb07 sections 1–3 EXECUTED 2026-12-08 (SHAP, fairness, monitoring); stopped at CHECKPOINT. FINAL TEST RUN ONCE 2026-12-08 13:51 (students confirmed): test MAE 1.580 (CV 1.582 ± 0.010), PR-AUC 0.807 (CV 0.812), cost 0.2626 (CV 0.2605); lock = done, never re-run.**

## 8. Never
Load/evaluate test before M7 or more than once; use description or taster_name as main-model features; fit any learner on validation/test rows; split without grouping by title; commit data/tokens/mapping/models; use DL or unapproved libs; copy Kaggle code; make checkpoint decisions.
