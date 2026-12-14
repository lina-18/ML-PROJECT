# Milestone 5 — Evaluation and model selection

**DRAFT — to be reviewed by the students**

Notebook: `notebooks/05_evaluation_selection.ipynb` (executed 2026-12-07, 13:48–17:04).

Evaluation protocol:
- Regression: GroupKFold(5) by `title`, the same deterministic folds as in M3 and M4.
- Binary task: StratifiedGroupKFold(5) by `title`.
- Only the training set is used. Results are mean ± std over the folds. The test set was not used.

## Decisions made
- **Plan (students, 2026-12-07):**
  - a final table with all model families, where SVR and k-NN are marked as 20k-subsample results;
  - RandomizedSearchCV (n_iter = 40, GroupKFold(5)) on LightGBM and ElasticNet;
  - nested CV (5 outer / 3 inner folds, with the same 40-candidate search inside) on the selected model only.
- **Model selection (students, M5 checkpoint):**
  - Rule: the tuned model with the lowest CV MAE. The M4 stack is kept only if it beats that model by more than one CV std.
  - Result: **LightGBM tuned** is selected. The stack is not kept: it is 0.0035 *worse* and better in 0/5 folds (`m5_stacking_rule.csv`).
  - The hyper-parameters are frozen in `src/config.py` (`FINAL_REGRESSOR_PARAMS`).
- **Costs for the binary task (students, M5 checkpoint):**
  - A false positive costs 2 and a false negative costs 1.
  - The threshold minimises the expected cost on the out-of-fold (OOF) probabilities, after a calibration check.
  - Sensitivity analysis for FP:FN cost ratios of 1:1, 2:1 and 3:1.
- **Threshold estimated honestly.** Besides the OOF cost, the threshold is also chosen on 4 folds and its cost measured on the 5th.
- **Classifier frozen for M7 (students, 2026-12-08): LightGBM without class weighting, threshold 0.67.**
  - **Reason (students):** its probabilities are calibrated, so the threshold matches the cost theory, c_FP / (c_FP + c_FN) = 2/3. `class_weight="balanced"` inflates the probabilities, and its 0.76 threshold just compensates for that.
  - **Condition set by the students:** the balanced model's out-of-fold expected cost must not be lower by more than one CV standard deviation. This was checked in notebook 05, **section 5.3**, with the threshold chosen on the other folds:
    - unweighted: 0.2613 ± 0.0028; balanced: 0.2612 ± 0.0043;
    - gain of the balanced model: +0.0002, against a threshold of 0.0028;
    - the balanced model is lower in 4/5 folds, always by ≤ 0.002;
    - **condition met**, so the balanced model is not preferred.
  - **Calibration:** ECE 0.005 vs 0.060; Brier 0.1385 vs 0.1436. The unweighted model's thresholds chosen on the other folds are 0.64–0.67, matching the theory.
  - **At the frozen thresholds:** precision 0.829 and recall 0.537 (balanced at 0.76: 0.829 and 0.539); cost 0.2605 vs 0.2606.
  - **Evidence kept in the notebook:** reliability curves and cost-vs-threshold curves (`m5_classifier_choice.png`) and the table `m5_classifier_choice.csv`.
  - **Frozen in `src/config.py`:** `FINAL_CLASSIFIER = "lgbm_clf"`, `FINAL_CLASSIFIER_PARAMS = {"class_weight": None}`, `FINAL_THRESHOLD = 0.67`.

## Results
| Model | CV MAE | RMSE | R² | Spearman |
|---|---|---|---|---|
| **LightGBM tuned** (lr 0.012, 1,626 trees, 140 leaves) | **1.582 ± 0.010** | 2.023 | 0.573 | 0.751 |
| LightGBM, **nested CV** (unbiased estimate of the procedure) | **1.583 ± 0.010** | 2.023 | 0.573 | 0.751 |
| Stacking (M4) | 1.585 ± 0.010 | 2.027 | 0.571 | — |
| LightGBM M4 defaults | 1.593 ± 0.009 | 2.037 | 0.566 | — |
| ElasticNet tuned (α 0.0017, l1 0.11) | 1.718 ± 0.007 | 2.170 | 0.508 | 0.709 |

Full table with all families: `results/tables/m5_comparison.csv` and `m5_mae_comparison.png`.

**Tuning.**
- The optimism of the search, measured as nested minus non-nested MAE, is only +0.001.
- Tuning gains 0.011 points over the M4 defaults for LightGBM, and nothing for ElasticNet.

**Binary task (≥ 90).**
- PR-AUC: LightGBM 0.812 (unweighted) and 0.813 (balanced); logistic regression 0.785 and 0.784.
- Calibration (ECE): unweighted LightGBM 0.005, unweighted logistic 0.013. The balanced versions reach 0.060–0.074: their probabilities are too high.
- Threshold at a 2:1 cost ratio, for the model the notebook picked (balanced LightGBM, best PR-AUC):
  - cost-minimising threshold 0.76, while the theory gives 0.667;
  - cost 0.2606 per wine (0.2612 ± 0.0043 with the threshold chosen on the other folds);
  - precision 0.829, recall 0.539, 25 % of wines flagged;
  - for comparison: cost 0.341 at the 0.5 threshold, and 0.381 for "flag nothing".
- Sensitivity:
  - optimal threshold 0.62 for 1:1, 0.76 for 2:1, 0.83 for 3:1;
  - keeping the 2:1 threshold costs +0.017 per wine if the true ratio is 1:1, and +0.012 if it is 3:1.

## Problems encountered
- **The first full run was stopped.**
  - The run started at 12:41 did not yet contain the students' checkpoint decisions (calibration check, ratios 1:1/2:1/3:1, simplicity rule against the tuned model).
  - It was stopped during the nested CV, the notebook was updated, and a complete new run was started at 13:48.
  - No result from the stopped run is used.
- **Run time.**
  - The LightGBM random search took 61 min and the nested CV 118 min (3 h 16 min for the whole notebook, more than the 2–3 h estimated).
  - Notebook 06 was started automatically afterwards and then stopped at the students' request (machine shutdown). It was re-run on 2026-12-08.
- **Wrong family label, fixed after the run.**
  - The final table labelled the stacking row as family "linear": the name contains "Ridge", which was matched before "Stacking".
  - The rule is fixed in the notebook source, and `m5_comparison.csv` and `m5_mae_comparison.png` were regenerated from the saved table.
  - The *executed output* of that cell still shows the old label until the next full run (`run_all.py`).
- **"Best PR-AUC" picks a miscalibrated model.**
  - The automatic rule picks the balanced LightGBM, by 0.001 of PR-AUC, which is noise.
  - That model is miscalibrated, so its threshold differs from the theory.
  - A first check was run outside the notebook. It is now part of the notebook as **section 5.3** (2026-12-08) and gives the same figures.
  - Section 5.3 is self-contained: it recomputes the out-of-fold probabilities of both models with the same folds and settings. It was executed **alone**, together with the setup cell, in a fresh kernel, so the 3-hour notebook did not have to be re-run.
  - The other cells keep their outputs from the 2026-12-07 run. A full `run_all.py` reproduces everything.

## Open questions
1. ~~Which classifier to freeze?~~ **Decided by the students on 2026-12-08:** LightGBM without class weighting, threshold 0.67 (see Decisions).
2. **For the instructor:** is selecting the binary model by PR-AUC, and then checking calibration, the right order? Or should calibration (Brier score) be part of the selection criterion when a threshold is derived from costs?
3. **For the instructor:** the nested CV shows almost no optimism (+0.001). Is it acceptable to report the non-nested tuned score in the final table, with the nested score next to it?
