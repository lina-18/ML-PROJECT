# Milestone 6 — Text (TF-IDF), clustering, leakage experiment, Isolation Forest

**DRAFT — to be reviewed by the students**

Notebook: `notebooks/06_text_unsupervised.ipynb` (executed 2026-12-08, 09:17–09:26).

Evaluation protocol:
- Only the training set is used; the test set was not loaded.
- Everything that is evaluated is cross-validated with the same GroupKFold(5) by `title` as M3–M5, with the TF-IDF vectorizer and the Isolation Forest inside the pipelines.
- Nothing from this milestone feeds the main model.

## Decisions made
- **Complementary analysis (students, 2026-12-07):** Isolation Forest, chosen instead of the 2-D SVD/PCA projection.
- **TF-IDF settings:** English stop words removed, unigrams and bigrams, `min_df = 5`, `max_df = 0.5`, sublinear tf, at most 50,000 terms.
- **Leakage experiment:** four comparisons on the same folds, against the M3/M4 references without text:
  - text only (TF-IDF → Ridge, alpha chosen on 0.3/1/3/10);
  - length only;
  - text + structured features.
- **Clustering:**
  - LSA, i.e. TruncatedSVD(100) followed by L2 normalisation, then KMeans with k from 2 to 12.
  - Rule fixed before the results: highest silhouette (computed on a 10k sample) for k ≥ 3.
  - NMF with the same number of topics.
  - Clusters are described with the score only *after* fitting.
- **Isolation Forest:**
  - 300 trees, on the main-model inputs, preprocessed as for tree models;
  - out-of-fold anomaly scores;
  - errors compared using the out-of-fold predictions of LightGBM with the M4 settings.

## Results
| Model (GroupKFold(5) by title) | MAE | R² |
|---|---|---|
| Text + structured features → Ridge | **1.154 ± 0.005** | 0.775 |
| Text only: TF-IDF → Ridge | **1.341 ± 0.009** | 0.697 |
| LightGBM, no text (M4) | 1.593 ± 0.009 | 0.566 |
| Ridge, no text (M3) | 1.718 ± 0.007 | 0.508 |
| Length only: log(word count) → Ridge | 2.110 ± 0.004 | 0.275 |
| Dummy | 2.538 ± 0.009 | 0.000 |

- **Leakage is large.**
  - Text alone beats the best honest model by 0.25 points of MAE.
  - Text added to the structured features would improve the MAE by about 0.4 points.
  - Spearman(word count, points) = 0.51.
  - The top terms are verdicts: "lacks", "watery", "dull" on one side; "gorgeous", "superb", "complex" on the other. Drinking-window years ("2022", "2030") are among the strongest positive terms.
- **Clustering.**
  - The silhouette is very low (0.032–0.042) and has no elbow. The rule gives k = 12, the upper bound of the range.
  - The clusters follow wine styles: crisp whites, citrus or stone-fruit whites, Pinot Noir, Bordeaux blends, oaky Chardonnay, wines for ageing…
  - Scores differ across clusters (Kruskal–Wallis, ε² = 0.090). The "ageing / rich / tannins" cluster averages 90.2 points with 61 % of wines ≥ 90; the "crisp, ready to drink" cluster averages 87.4.
  - KMeans and NMF agree moderately (ARI 0.35).
- **Isolation Forest.**
  - The atypical 5 % are mostly non-vintage wines (30 % vs 2 % in the rest), wines without a price (32 % vs 6 %), old Ports and Madeiras, cheap Californian blends and cult wines.
  - Model error on them is **not larger**: MAE 1.607 vs 1.593, difference +0.014 ± 0.048 over folds, positive in 3/5 folds; Spearman(anomaly, |error|) = 0.008.
  - The anomaly score will be used only for input-drift monitoring (M7).

Figures:
- `m6_description_length.png`
- `m6_leakage_comparison.png`
- `m6_text_top_terms.png`
- `m6_kmeans_selection.png`
- `m6_clusters_points.png`
- `m6_iforest_error.png`

Tables: `results/tables/m6_*.csv`.

## Problems encountered
- **Interrupted first run.** The first full run, started automatically on 2026-12-07 after notebook 05, was stopped at the students' request because the machine was being shut down. It was re-run from scratch on 2026-12-08; earlier `m6_*` files from the 3k-row dry run were all overwritten.
- **k at the boundary of the range.** The silhouette rule selected k = 12. The choice is reported as it is, without changing the rule after seeing the result.
- **Isolation Forest cut-off.** The default `contamination="auto"` flags almost no wine (0.0 %). The analysis therefore uses the top 5 % of scores within each fold, a rule fixed in the notebook before the run.
- **Cosmetic issue.** In `m6_clusters_points.png`, the cluster sizes printed under the x-axis labels overlap. To be fixed at the next full run (not worth a re-run).

## Open questions for the instructor
1. For the clustering, is it acceptable to report a partition whose silhouette is very low (≈ 0.04) as descriptive "styles"? Or should we conclude that the text has no cluster structure and stop at the NMF topics?
2. The Isolation Forest uses target-encoded inputs: winery and region are encoded with their mean score, learned on the training folds. Is this acceptable for an *unsupervised* anomaly detector, or should it use only non-target encodings, such as frequency encoding?
3. Should the leakage result (text-only MAE 1.34) be mentioned in the report's limitations, as a warning against published results on this dataset that use the description?
