# Predicting wine critic scores before review

**Machine Learning project — final report**

Authors: *[student names]* · Programme: *[programme / course]* · Date: December 2026

---

## Abstract

We estimate the score a WineEnthusiast critic will give a wine using only information available before the tasting: origin, grape variety, producer, designation, vintage and price. The intended user is a wine buyer, either an importer or a retailer. On 119,988 de-duplicated reviews, we split the data by wine title so that no wine appears on both sides. The best model is a tuned LightGBM regressor. Its cross-validated mean absolute error (MAE) is 1.582 ± 0.010 points, and it reaches 1.580 on a held-out test set evaluated once. A secondary classifier flags wines likely to score 90 or more, with a decision threshold derived from an explicit cost assumption. At that threshold, 82 % of flagged wines reach 90 on the test set. The test results fall within the range we recorded before opening the test set. We also show that the review text, which is often used on this dataset, leaks the target, and we discuss two limitations: the model cannot account for differences between critics, and it rarely flags inexpensive high-scoring wines.

---

## 1. Problem and objectives

Critic scores influence both the price and the sales of wine. A buyer who could anticipate a score before it is published could choose better which wines to list or import. We therefore frame the task as a regression on the score (`points`, an integer between 80 and 100). We add a binary task that matches a common commercial claim: will the wine reach 90 points?

The main constraint is the time of prediction. Only information that exists before the review may be used. This excludes the review text (`description`), which is written together with the score, and the identity of the critic (`taster_name`), which a buyer does not know in advance. Because the score is bounded and errors are read in points, MAE is the main metric. RMSE, R² and Spearman's rank correlation are reported as secondary metrics. For the binary task we use PR-AUC, because the classes are imbalanced (38 % positives), together with precision, recall and an expected cost.

## 2. Data

We use the file `winemag-data-130k-v2.csv` from the Kaggle dataset *Wine Reviews* (Thoutt, 2017). It contains 129,971 reviews scraped from WineEnthusiast in June 2017 and is licensed under CC BY-NC-SA 4.0. The preparation was as follows:

- We removed 9,983 exact duplicates (7.7 %), leaving 119,988 rows.
- We deleted the critics' Twitter handles when loading the data and pseudonymised the critics' names (Taster_A, Taster_B, …). The mapping was never saved.
- We extracted the vintage from the title.

**Split.** The data were split once, with a fixed seed (42), into a training set (96,016 rows, 80 %) and a test set (23,972 rows). The split uses `GroupShuffleSplit` grouped by title, so that a wine reviewed several times cannot appear in both sets. The score distribution is almost identical in the two sets (mean 88.45 vs 88.41; Kolmogorov–Smirnov p = 0.50). All exploratory analysis, preprocessing choices, tuning and model selection used the training set only. The test set was read exactly once, at the end (section 7).

**Exploratory statistics (training set).** Because the sample is large, almost every test is significant, so we interpret effect sizes rather than p-values.

| Relationship | Test | Effect size |
|---|---|---|
| Price vs score | Spearman | ρ = 0.615 (large) |
| Score by country (top 10) | Kruskal–Wallis | ε² = 0.047 (small to medium) |
| Country vs score ≥ 90 | χ² | Cramér's V = 0.171 (small) |
| Score by critic | Kruskal–Wallis | ε² = 0.095 (medium) |

We used non-parametric tests because normality and equal variances were rejected. Price is the strongest single signal. The critic effect is larger than the country effect, which already suggests a limit for any model that cannot observe the critic.

## 3. Preparation and leakage control

Every step that learns from data — imputation, encoding, scaling and feature statistics — sits inside a scikit-learn `Pipeline`. It is therefore re-fitted on the training folds only, within each cross-validation fold.

**Missing values.**
- Price is missing for 7.2 % of wines. The missingness is not completely at random: it depends strongly on the country (0.4 % in the US vs 14–20 % in several European countries).
- We compared three imputations: global median, median by country, and iterative imputation. They gave the same CV MAE to within 0.001 point. We therefore kept the country median, as the simplest option within one standard deviation of the best, together with a missing-value indicator.
- Gradient-boosting models instead receive the missing values directly, which they handle natively. This choice also made no measurable difference (section 4).
- `region_2` is structurally missing outside the US and is encoded as "not applicable".

**Price errors.** Two clear price errors were set to missing: a price equal to the vintage year, and a $3,300 Bordeaux rated 88. No rows were removed.

**Transformations and features.**
- Price is log-transformed (skewness 19.2 → 0.68).
- Engineered features: wine age, a non-vintage flag, price relative to the country (fitted on training folds), blend and designation flags, and a flag for the availability of `region_2`.

**Encoding.**
- Several columns have very high cardinality: 15,696 wineries and 32,571 designations.
- Country is one-hot encoded. The other categorical columns use cross-fitted target encoding (Micci-Barreca, 2001).
- With a ridge regression, this hybrid encoding beat one-hot encoding with rare-category grouping in every fold (MAE 1.718 vs 1.767), with 46 features instead of about 415.

## 4. Models

All regression models were compared with the same five grouped folds (`GroupKFold` by title). The comparisons are therefore paired, and results are reported as mean ± standard deviation over folds. The binary task uses `StratifiedGroupKFold`. Following the project brief, the kernel SVR and k-NN were trained on a stratified subsample of 20,000 rows. For a fair comparison, a ridge regression was also re-run on the same subsample.

| Model | Data | CV MAE | R² |
|---|---|---|---|
| Dummy (mean) | full | 2.538 ± 0.009 | 0.000 |
| Ridge / Lasso / ElasticNet | full | 1.718 ± 0.007 | 0.508 |
| Ridge | 20k | 1.795 ± 0.028 | 0.463 |
| k-NN (k = 30) | 20k | 1.735 ± 0.029 | 0.493 |
| SVR, RBF kernel | 20k | 1.718 ± 0.028 | 0.500 |
| Decision tree, pruned (ccp_alpha) | full | 1.709 ± 0.009 | — |
| Random forest | full | 1.610 ± 0.011 | 0.557 |
| CatBoost | full | 1.595–1.597 | 0.566–0.568 |
| LightGBM (M4 defaults) | full | 1.593 ± 0.009 | 0.566 |
| Stacking (ElasticNet + RF + LightGBM → Ridge) | full | 1.585 ± 0.010 | 0.571 |
| **LightGBM, tuned** | full | **1.582 ± 0.010** | **0.573** |
| LightGBM, tuned — nested CV | full | 1.583 ± 0.010 | 0.573 |

*Table 1. Cross-validated regression results (training set). Full comparison in `results/tables/m5_comparison.csv`.*

**Linear models.** The three regularised linear models are indistinguishable. With 96,000 rows and 46 features, the penalty has little variance to remove, and the models are limited by bias rather than variance. We studied the Lasso in detail; its formulation and regularisation path are given in the mathematical appendix (`docs/math_section.md`). Price and producer enter the path first. The one-standard-error rule keeps 17 of the 46 features at a cost of only 0.005 points of MAE.

**Non-linear models.** On the same 20,000 rows, the RBF SVR and k-NN beat ridge regression in every fold. This indicates that the problem is non-linear and motivated the use of tree ensembles on the full data. Boosting improves on ridge regression by about 0.12 points of MAE in every fold, and R² rises from 0.51 to 0.57.

**Robustness checks.**
- Within the boosting family, the differences between LightGBM and CatBoost, and between native and imputed handling of missing prices, are all below 0.004 points, that is, within noise.
- The out-of-bag error of the random forest was optimistic by 0.08 points for titles with several reviews. This confirms that grouping by title matters.

**Tuning and selection.**
- LightGBM and ElasticNet were tuned by randomised search (40 candidates, grouped CV; Bergstra & Bengio, 2012).
- Tuning gained 0.011 points for LightGBM and nothing for ElasticNet.
- To estimate the optimism of the search, the whole tuning procedure was repeated inside a nested cross-validation (5 outer and 3 inner folds; Cawley & Talbot, 2010). The nested estimate (1.583) is within 0.001 of the non-nested one, so the selection is not over-fitted.
- Before seeing the results, we fixed a simplicity rule: stacking would be kept only if it beat the best single model by more than one CV standard deviation. It did not, so the tuned LightGBM was selected.

**Binary task.**
- An unweighted LightGBM classifier reaches PR-AUC 0.812 ± 0.004 (logistic regression: 0.785).
- A version with balanced class weights had the same PR-AUC (0.813) but was poorly calibrated (expected calibration error 0.060 vs 0.005).
- We assumed that a false positive costs twice as much as a false negative (c_FP = 2, c_FN = 1). A wine wrongly bought as "90+" ties up capital and damages the claim, whereas a missed wine is only an opportunity cost.
- With calibrated probabilities, the cost-optimal threshold is c_FP / (c_FP + c_FN) = 2/3 (Elkan, 2001). The threshold that minimised the cost on the out-of-fold probabilities was 0.67, in agreement with the theory.
- We kept the calibrated unweighted model with this threshold. A sensitivity analysis shows that using the 2:1 threshold when the true ratio is 1:1 or 3:1 would cost an extra 0.012–0.017 per wine.

## 5. Interpretation

SHAP values (Lundberg & Lee, 2017) were computed with `TreeExplainer`. To avoid explaining the model on data it had seen, they were also computed out-of-fold, each fold model explaining held-out wines. Both versions give the same ranking (rank correlation 0.97).

| Feature | mean \|SHAP\| (points, out-of-fold) |
|---|---|
| price | 0.98 |
| winery | 0.86 |
| vintage | 0.33 |
| region_1 | 0.23 |
| designation | 0.23 |
| country, variety | 0.19 |
| region_2, province | 0.12–0.14 |

The model relies mainly on two signals: price and the producer's past track record, captured by the target encoding. Its contribution increases roughly linearly with log price, by about 0.85 points per doubling of the price. The apparent preference for young wines probably reflects when the reviews were written rather than wine quality, because age is computed from the 2017 scrape date. The same two features ranked first in the permutation importance of the random forest. These are associations learned by the model, not causal effects.

## 6. Fairness analysis

Errors were analysed by group on the out-of-fold predictions of the training set.

**Regression.** There is no systematic bias by country or by price tier: mean errors range from −0.03 to +0.06 points. Accuracy does vary, with an MAE of 1.36 for Italy and Austria against 1.75 for the US and Argentina. The clear differences appear by critic. The model under-predicts by up to 0.26 points for the most generous critics and over-predicts by up to 0.19 points for the strictest. Since the critic is unknown before the review, this bias cannot be corrected; it is a limitation of the task rather than of the model.

**Classification.** The classifier is uneven across price tiers. Its precision stays between 0.76 and 0.91 in every tier, so a flag has the same meaning throughout. Its recall, however, follows price closely: 0.02 below $15, 0.14 for $15–30, and 0.97 at $100 and above. The equal-error-rate criterion of Hardt et al. (2016) is therefore far from met. This follows from price being the strongest input and from very different base rates (3 % of wines below $15 reach 90, against 89 % above $100). In practice, the flag almost never identifies inexpensive 90-point wines, although these are exactly the bargains a buyer would be looking for.

## 7. Final test evaluation

Before opening the test set, we recorded the expected results and an acceptable range (cross-validation mean ± 2 standard deviations) in the project log. The configuration was frozen in `src/config.py`. The evaluation script refuses to run without an explicit confirmation, and it writes a lock file before reading the test set, so the evaluation could be run only once. Both models were re-fitted on the full training set and evaluated once on the 23,972 test rows. Confidence intervals come from 1,000 bootstrap resamples over titles.

| Metric | Cross-validation | Test | Test 95 % CI |
|---|---|---|---|
| MAE | 1.582 ± 0.010 | **1.580** | 1.563–1.596 |
| RMSE | 2.023 ± 0.007 | 2.019 | 2.000–2.039 |
| R² | 0.573 ± 0.002 | 0.572 | 0.563–0.580 |
| Spearman ρ | 0.751 ± 0.001 | 0.750 | 0.744–0.757 |
| PR-AUC (≥ 90) | 0.812 ± 0.004 | 0.807 | 0.799–0.815 |
| Expected cost per wine (threshold 0.67) | 0.2605 ± 0.0036 | 0.2626 | 0.256–0.270 |
| Precision / recall (threshold 0.67) | 0.829 / 0.537 | 0.823 / 0.532 | — |

*Table 2. Cross-validation (training set) vs single test evaluation.*

All test values lie within the ranges set in advance, and each cross-validation mean lies within the corresponding test interval. The grouped cross-validation therefore gave a reliable estimate. The slightly lower PR-AUC (−0.005) is compatible with sampling variation.

In practical terms:
- The model predicts a wine's score to within about 1.6 points on average.
- It explains 57 % of the variance.
- Among the wines it flags as 90+, 82 % reach that score, and it identifies about half of all 90+ wines.
- The cost-based threshold lowers the expected cost by about 10 % compared with the default threshold of 0.5.

No model or parameter was changed after the test.

## 8. Text and unsupervised analyses

**Leakage experiment.** We checked how much the review text leaks the target, using TF-IDF vectors fitted on the training folds only.

| Model | CV MAE |
|---|---|
| Ridge on the text alone | 1.341 |
| Our best model, without text | 1.582 |
| Text combined with the structured features | 1.154 |
| Text length alone | 2.110 |

- The text alone outperforms our best honest model, and adding it to the structured features would cut the error by a further 0.4 points.
- Text length alone carries a strong signal: Spearman ρ = 0.51 between word count and score.
- The most predictive terms are verdicts ("superb", "complex" vs "dull", "watery").
- The description is a by-product of the score, not a predictor available before it. Results on this dataset that use the description should therefore be read with caution.

**Clustering.** KMeans on the latent semantic projection of the text (Deerwester et al., 1990), with k chosen by silhouette, gives groups that read as wine styles. Examples are crisp whites, Bordeaux blends and wines for ageing; the latter group averages 90.2 points. The silhouette, however, is very low (about 0.04), so these clusters are descriptive rather than a real structure in the data.

**Isolation Forest.** An Isolation Forest (Liu et al., 2008) on the model inputs isolates non-vintage wines, wines without a price and some old fortified wines. The model's error is not larger on these atypical wines (+0.014 ± 0.048 points). The anomaly score is therefore kept only as an input-drift indicator for monitoring.

## 9. Deployment and monitoring

**API.**
- The final models are served by a FastAPI application (`api/main.py`, endpoint `/predict`).
- It accepts only pre-review fields and rejects `description` and `taster_name`.
- It returns the predicted score, the probability of reaching 90 and the flag, with warnings for a missing price, a price outside the training range, or a producer or country not seen in training.
- The API serves the models exactly as evaluated, fitted on the training set only.
- In real production, the frozen pipeline would be re-fitted on train + test without new tuning, and then monitored.

**Monitoring plan.**
- Monthly checks on input drift: population stability index on price, mix of origins, share of unseen producers, and Isolation Forest scores.
- Monthly checks on output drift: distribution of predicted scores and share of flagged wines.
- Quarterly review of performance by country and price tier, once the real scores are published.
- Yearly retraining on fresh data.

## 10. Limitations and future work

**Limitations.**
- The data come from a single magazine, scraped in 2017.
- Prices were recorded at review time and may differ from purchase prices.
- Wine age is confounded with the review date.
- The model predicts the score of an average critic, and the critic effect (ε² = 0.095) is beyond its reach.
- With R² ≈ 0.57, predictions are pulled toward the mean, so exceptional wines are under-estimated at the top and over-estimated at the bottom.
- The binary flag strongly favours expensive wines.

**Future work.** Because the test set has been opened, we took no further modelling decisions. The most useful extension would be thresholds specific to each price tier, or a cost matrix that depends on price, to recover the inexpensive 90-point wines. These would have to be chosen by cross-validation on new training data and assessed on a new, unopened test set. In the meantime, a buyer looking for bargains can rank wines by predicted score within a price tier. Fresher and multi-source data, with review dates, would also allow the vintage effect to be separated from the review date and would reduce the dependence on a single panel of critics.

## 11. Conclusion

From pre-review information alone, the score of a wine can be predicted to within about 1.6 points, an improvement of 0.95 points over a constant prediction and 0.14 points over a linear model. The gain mainly comes from price and the producer's history, captured by gradient boosting. The evaluation protocol worked as intended: splitting by title, keeping all fitting inside pipelines and fixing the decision rules in advance produced cross-validation estimates that the single test evaluation confirmed. The two main limitations concern the task rather than the method. The critic is unknown at prediction time, and the binary flag rarely identifies inexpensive 90-point wines.

---

## References

- Bergstra, J. & Bengio, Y. (2012). Random search for hyper-parameter optimization. *JMLR*, 13, 281–305.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Cawley, G. C. & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079–2107.
- Deerwester, S. et al. (1990). Indexing by latent semantic analysis. *JASIS*, 41(6), 391–407.
- Elkan, C. (2001). The foundations of cost-sensitive learning. *IJCAI 2001*, 973–978.
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
- Hardt, M., Price, E. & Srebro, N. (2016). Equality of opportunity in supervised learning. *NeurIPS 29*.
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
- Kaufman, S., Rosset, S., Perlich, C. & Stitelman, O. (2012). Leakage in data mining: formulation, detection, and avoidance. *ACM TKDD*, 6(4).
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS 30*.
- Liu, F. T., Ting, K. M. & Zhou, Z.-H. (2008). Isolation forest. *ICDM 2008*, 413–422.
- Lundberg, S. M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations*, 3(1), 27–32.
- Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS 31*.
- Thoutt, Z. (2017). *Wine Reviews* [dataset]. Kaggle. CC BY-NC-SA 4.0.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *JRSS B*, 58(1), 267–288.

The complete list, with links, is in `docs/references.md`.

## Appendix — reproducibility and use of AI

**Reproducibility.**
- The project runs end-to-end with `python run_all.py`, which executes notebooks 01 to 07 in order.
- A single seed (`RANDOM_STATE = 42`, in `src/config.py`) is used throughout, and all paths are relative.
- The data and the trained models are not versioned.
- Figures and tables cited in this report are in `results/figures` and `results/tables`, prefixed by milestone (m1_ … m7_).
- Decisions, problems and open questions for each milestone are recorded in `docs/logs/`.

**Use of AI.** An AI coding assistant (Claude Code) was used for implementation, under the rules of the project brief. The students took every modelling decision at the checkpoints, and each session is logged in `docs/ai_usage_log.md`.
