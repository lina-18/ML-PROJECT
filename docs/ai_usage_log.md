# AI usage log

For the report appendix (AI usage declaration).

## 2026-11-26 — Milestone 1
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:** created the virtual environment and installed the allowed libraries; created the repository skeleton (folders, `.gitignore`, `CLAUDE.md` from the brief, `README.md`, `run_all.py`, `requirements.txt`); wrote `src/config.py` and `src/data.py` (`load_raw`, `clean_basic`, `make_split`, `load_train`); wrote and executed `notebooks/01_scoping_eda.ipynb` (split, EDA, 4 statistical tests with effect sizes); drafted the Milestone 1 log and `docs/references.md`.
- **Checks done by the agent:** compared every number written in the notebook's interpretation cells with the executed outputs and corrected those that did not match; found and quantified a limitation of the vintage regex.
- **Files touched:** `.gitignore`, `CLAUDE.md`, `README.md`, `requirements.txt`, `run_all.py`, `src/__init__.py`, `src/config.py`, `src/data.py`, `notebooks/01_scoping_eda.ipynb`, `results/figures/m1_*.png`, `results/tables/m1_*.csv`, `docs/logs/milestone_1.md`, `docs/references.md`, `docs/ai_usage_log.md`; `data/processed/train.parquet`, `data/processed/test.parquet` (not committed).

## 2026-11-26 — Milestone 1 checkpoint and Milestone 2
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:** recorded the students' M1 checkpoint decisions (binary task kept, seed 42 and split frozen). M2: wrote `src/features.py` (`WineFeatureEngineer`, `PriceTransformer` with 3 imputation strategies), `src/pipeline.py` (`build_preprocessor`, `build_model`), `src/evaluation.py` (grouped CV helper and comparison table), `src/plotting.py` (shared figure style), `tests/test_pipeline.py` (fold test with unseen categories); wrote and executed `notebooks/02_preparation.ipynb` (missing-data mechanisms, outliers, transformations, features, imputation and encoding CV comparisons, Lasso feature selection); drafted the M2 log.
- **Checks done by the agent:** interpretation cells were written only after execution, from the actual outputs; the per-fold encoding gap was verified; suspicious prices were inspected row by row.
- **Files touched:** `src/config.py`, `src/features.py`, `src/pipeline.py`, `src/evaluation.py`, `src/plotting.py`, `tests/__init__.py`, `tests/test_pipeline.py`, `notebooks/02_preparation.ipynb`, `results/figures/m2_*.png`, `results/tables/m2_*.csv`, `docs/logs/milestone_1.md`, `docs/logs/milestone_2.md`, `docs/references.md`, `docs/ai_usage_log.md`, `CLAUDE.md`.

## 2026-11-26/27 — Milestone 3
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:** extended `src/pipeline.py` (model registry `MODELS`, `build_model`) and `src/evaluation.py` (binary CV, stratified 20k subsample, grid search helper); wrote and executed `notebooks/03_baseline_linear_svm_knn.ipynb` (dummy baselines, Ridge/Lasso/ElasticNet grids, residual diagnostics, logistic/LDA/NB on the binary task, linear and RBF SVR, k-NN and curse of dimensionality, Lasso path, comparison table); filled the results paragraphs of the Lasso draft in `docs/math_section.md`; drafted the M3 log.
- **Checks done by the agent:** interpretation cells written only after execution, from the actual outputs; paired fold-by-fold comparison of SVR/k-NN vs Ridge on the same 20k subsample; notebook re-run in full after an interrupted first run.
- **Files touched:** `src/pipeline.py`, `src/evaluation.py`, `notebooks/03_baseline_linear_svm_knn.ipynb`, `results/figures/m3_*.png`, `results/tables/m3_*.csv`, `docs/math_section.md`, `docs/logs/milestone_3.md`, `docs/references.md`, `docs/ai_usage_log.md`.

## 2026-12-07 — Milestone 4
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - added the `native` price strategy (`src/features.py`) and `BOOSTING_PRICE_STRATEGY` (`src/config.py`);
  - added the `native_cat` encoding plus tree, RF, LightGBM and CatBoost models (`src/pipeline.py`);
  - added grouped early stopping (`src/evaluation.py`) and the two-level out-of-fold stacking (`src/stacking.py`);
  - extended the fold test (`tests/test_pipeline.py`);
  - wrote and executed `notebooks/04_trees_ensembles.ipynb`;
  - drafted the M4 log.
- **Checks done by the agent:**
  - early stopping uses an inner grouped split only;
  - the stack is evaluated with nested grouped CV;
  - paired fold-by-fold comparisons;
  - interpretations written after execution from the actual outputs; one statement about the tree's first split was corrected after looking at the figure;
  - the stacking rule was applied as decided before the run, with no change after seeing the result.
- **Files touched:** `src/config.py`, `src/features.py`, `src/pipeline.py`, `src/evaluation.py`, `src/stacking.py`, `tests/test_pipeline.py`, `notebooks/04_trees_ensembles.ipynb`, `results/figures/m4_*.png`, `results/tables/m4_*.csv`, `docs/logs/milestone_4.md`, `docs/references.md`, `docs/ai_usage_log.md`, `CLAUDE.md`.

## 2026-12-07/08 — Milestone 5 (and preparation of M6/M7)
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - added `random_search()` and `nested_cv()` to `src/evaluation.py`;
  - wrote and executed `notebooks/05_evaluation_selection.ipynb`:
    - metric justification;
    - random searches on ElasticNet and LightGBM;
    - the stacking simplicity rule;
    - nested CV;
    - the binary task with `class_weight`, calibration check, cost-minimising threshold, cross-validated threshold and 1:1/2:1/3:1 sensitivity;
    - the final table with all model families;
  - after the run: fixed the family label of the stacking row (table and figure regenerated), and checked the threshold of the unweighted LightGBM outside the notebook (reported as such);
  - recorded the frozen regressor in `src/config.py`;
  - prepared M6 (`notebooks/06_text_unsupervised.ipynb`; students' choice: Isolation Forest);
  - prepared M7 without executing it and without reading the test set: `src/final_model.py`, `src/final_evaluation.py` (one-shot guard: confirmation phrase plus a lock file written before the test set is read), `api/main.py` (FastAPI), `tests/test_api.py`, `notebooks/07_interpretation_fairness_final.ipynb`;
  - fixed the notebook 06 name in `run_all.py`.
- **Checks done by the agent:**
  - dry runs of notebooks 05–07 on 3,000 training rows before the full runs;
  - API and guard tests use small models on training rows and a temporary lock file;
  - the first M5 run was discarded because the checkpoint decisions came in during it.
- **Decisions left to the students:** which classifier to freeze (balanced vs unweighted LightGBM).
- **Files touched:**
  - `src/config.py`, `src/evaluation.py`, `src/final_model.py`, `src/final_evaluation.py`;
  - `api/__init__.py`, `api/main.py`, `tests/test_api.py`;
  - `notebooks/05_evaluation_selection.ipynb`, `notebooks/06_text_unsupervised.ipynb`, `notebooks/07_interpretation_fairness_final.ipynb`;
  - `results/figures/m5_*.png`, `results/tables/m5_*.csv`;
  - `docs/logs/milestone_5.md`, `docs/references.md`, `docs/ai_usage_log.md`;
  - `run_all.py`, `CLAUDE.md`.

## 2026-12-08 — Milestone 6
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - executed `notebooks/06_text_unsupervised.ipynb`:
    - description length vs score;
    - leakage experiment: text only, length only, text + structured, on the M3–M5 folds;
    - top Ridge terms;
    - LSA + KMeans with elbow and silhouette, NMF topics, cluster profiles with Kruskal–Wallis;
    - Isolation Forest with out-of-fold anomaly scores vs LightGBM out-of-fold errors;
  - wrote the interpretations from the actual outputs, after checking the figures;
  - drafted the M6 log.
- **Checks done by the agent:**
  - the TF-IDF and the Isolation Forest are fitted inside the CV pipelines;
  - the descriptive fits (top terms, clustering) are on the training set only;
  - the k-selection and top-5 % rules were fixed before the run;
  - no feature or setting of the main model was changed.
- **Files touched:** `notebooks/06_text_unsupervised.ipynb`, `results/figures/m6_*.png`, `results/tables/m6_*.csv`, `docs/logs/milestone_6.md`, `docs/ai_usage_log.md`, `CLAUDE.md`.

## 2026-12-08 — Milestone 5, classifier frozen
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - added section 5.3 to `notebooks/05_evaluation_selection.ipynb`: calibration and expected cost of the unweighted vs balanced LightGBM, with the threshold chosen on the other folds, plus the students' rule (balanced preferred only if cheaper by more than 1 CV std);
  - executed that section alone, with the setup cell, in a fresh kernel;
  - recorded the students' decision (unweighted LightGBM, threshold 0.67) in the notebook, in `src/config.py` and in `docs/logs/milestone_5.md`;
  - re-ran the API and guard tests (they pass; the test set is not read).
- **Files touched:** `notebooks/05_evaluation_selection.ipynb`, `src/config.py`, `results/tables/m5_classifier_choice.csv`, `results/figures/m5_classifier_choice.png`, `docs/logs/milestone_5.md`, `docs/ai_usage_log.md`, `CLAUDE.md`.

## 2026-12-08 — Milestone 7 (up to the checkpoint)
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - executed `notebooks/07_interpretation_fairness_final.ipynb` up to the CHECKPOINT: SHAP on the final regressor (training rows), fairness on out-of-fold predictions by country / price tier / taster, and the monitoring plan;
  - wrote the interpretations after checking the figures; three figures were corrected before injection;
  - corrected one claim in the monitoring plan that section 2 does not support;
  - drafted the M7 log.
- **Test set:** NOT read. `RUN_FINAL_TEST = False`, no lock file, `models/` empty. The test evaluation waits for the students' confirmation.
- **Files touched:** `notebooks/07_interpretation_fairness_final.ipynb`, `results/figures/m7_*.png`, `results/tables/m7_*.csv`, `docs/logs/milestone_7.md`, `docs/ai_usage_log.md`, `CLAUDE.md`.

## 2026-12-08 — Milestone 7, before the test evaluation
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - recorded the expected CV results in `docs/logs/milestone_7.md` before any test access;
  - checked that the fairness analysis uses out-of-fold predictions (yes) and that SHAP does (no: it was in-sample);
  - added out-of-fold SHAP (section 1.1) and re-ran notebook 07 up to the checkpoint;
  - wrote its interpretation.
- **Test set:** still NOT read (no lock file, `models/` empty).
- **Files touched:** `notebooks/07_interpretation_fairness_final.ipynb`, `results/figures/m7_shap_insample_vs_oof.png`, `results/tables/m7_shap_importance_oof.csv`, `docs/logs/milestone_7.md`, `docs/ai_usage_log.md`.

## 2026-12-08 — Milestone 7, one-shot final test evaluation
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:**
  - ran the final test evaluation once, after the students' confirmation;
    - command: `python -m src.final_evaluation --confirm "..."`;
    - time: 13:51–13:55;
    - the lock now has status `done`;
  - re-ran notebook 07, which reloads the results from the lock;
  - recorded the test results next to the CV results in `docs/logs/milestone_7.md`.
- **Models:** no change to any model or setting after the test.
- **Files touched:**
  - `results/final_evaluation_lock.json`
  - `results/tables/m7_test_regression.csv`
  - `results/tables/m7_test_binary.csv`
  - `models/*` (git-ignored)
  - `notebooks/07_interpretation_fairness_final.ipynb`
  - `docs/logs/milestone_7.md`
  - `docs/ai_usage_log.md`
  - `CLAUDE.md`

## 2026-12-08 — Milestone 7, decisions after the test
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:** recorded the students' decisions in notebook 07 (markdown only, no re-execution, test set not touched):
  - the API keeps the evaluated models (no retraining); a refit on train + test, without re-tuning, is mentioned for real production (section 5, "Deployment");
  - no price-tier thresholds; they are future work, based on the bias analysis by price tier (new section 6, "Limitations and recommendations").
- **Files touched:**
  - `notebooks/07_interpretation_fairness_final.ipynb`
  - `docs/logs/milestone_7.md`
  - `docs/ai_usage_log.md`

## 2026-12-08 — Final report draft
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did:** drafted the final report for the instructor (`reports/final_report.md`) from the milestone logs and the results tables. No new computation was run and the test set was not touched. The students must review and rewrite it.
- **Files touched:**
  - `reports/final_report.md`
  - `docs/ai_usage_log.md`

## 2026-12-14 — Git repository and push to GitHub
- **Tool:** Claude Code (Claude Opus 5.5) in VS Code.
- **What it did (at the students' request):**
  - initialised the git repository on branch `main`;
  - added `.vscode/` and `.claude/` to `.gitignore`;
  - checked that no data, trained model, token or real taster name is versioned;
  - committed and pushed to `github.com/lina-18/ML-PROJECT`.
- **Files touched:**
  - `.gitignore`
  - `docs/ai_usage_log.md`
