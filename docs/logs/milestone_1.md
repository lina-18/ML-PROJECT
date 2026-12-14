# Milestone 1 — Scoping and statistical EDA

**DRAFT — to be reviewed by the students**

## Checkpoint decisions (taken by the students, 2026-11-26)
1. **Binary task kept** as secondary task: `points ≥ 90` vs not (38.1 % positives in train). Its CV will use `StratifiedGroupKFold`.
2. **Seed 42 and the grouped 80/20 split are frozen.** `train.parquet` / `test.parquet` are final; the test set is not used until Milestone 7.

## Decisions made
- Raw file read with `index_col=0`; `taster_twitter_handle` deleted on load; `taster_name` pseudonymised to `Taster_A`…`Taster_S` (alphabetical order, mapping kept in memory only, never saved).
- Text cleaning: whitespace stripped, empty strings set to missing.
- **9,983 exact duplicate rows removed** (7.68 % of 129,971) → 119,988 rows.
- `vintage` extracted from `title` with `\b(19|20)\d{2}\b`, kept only in [1900, 2017]; 3.6 % missing (mostly non-vintage wines, legitimately NaN).
- Grouped split by `title` with `GroupShuffleSplit(test_size=0.2, random_state=42)` → **train 96,016 / test 23,972**, no title on both sides (asserted). Target distribution almost identical (mean 88.45 vs 88.41; share ≥ 90: 38.1 % vs 37.7 %; KS D = 0.006, p = 0.50). Test set deleted from memory afterwards; all EDA on train only.
- Spearman (not Pearson) for correlations because of the skewed price and bounded integer target.
- Kruskal–Wallis instead of ANOVA: normality rejected for 8 of 10 countries and Levene rejects equal variances (p ≈ 1e-248).
- Interpretation based on effect sizes, given the statistical power with n ≈ 96k.
- Tasters with < 30 reviews (2 of 19) excluded from the taster test; pairwise follow-up with Mann–Whitney + Holm, rank-biserial r.

Key results (train):

| Test | Statistic | Effect size | Reading |
|---|---|---|---|
| Spearman price vs points | ρ = 0.615 [0.611, 0.619] | ρ = 0.615 | large |
| Kruskal–Wallis points ~ country (top 10) | H = 4326.5, df = 9 | ε² = 0.047 | small-to-medium |
| χ² country (top 10 + Other) vs ≥ 90 | χ² = 2817.6, df = 10 | V = 0.171 | small |
| Kruskal–Wallis points ~ taster | H = 7227.8, df = 16 | ε² = 0.095 | medium |

All p-values < 1e-300.

## Problems encountered
- The vintage regex takes the first year in the title, which is wrong when the winery or cuvée name contains a year ("1912 Winemakers 2011 …", "NV 1904 Cuvée …"). Affects 70 training rows (< 0.1 %).
- High missingness: `region_2` 61 % (structural, US only), `designation` 29 %, `taster_name` 21 %, `region_1` 16 %, `price` 7 %.
- Very high cardinality: `designation` 32,571 levels (22,195 singletons), `winery` 15,696.
- Geographic imbalance: US = 42 % of reviews.
- Taster effect is likely confounded with region (tasters specialise by country); the most extreme pairwise differences involve tasters with few reviews.

## Open questions for the instructor
- Is it acceptable to improve the vintage rule (take the last year in the title; set wines marked "NV" to missing) instead of the prescribed first-match regex, given it affects < 0.1 % of rows?
- Should the taster bias test control for country (e.g. compare tasters within the same country), or is the descriptive test enough for M1?
