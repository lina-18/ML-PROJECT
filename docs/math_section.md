# Mathematical section — the Lasso

> **DRAFT — the students must rewrite this section in their own words** (course rule: you must be able to explain every claim in the oral defence). Model chosen by the students at the M3 checkpoint (2026-11-27): **Lasso**.

## 1. The optimisation problem

We have $n$ training wines, a feature matrix $X \in \mathbb{R}^{n \times p}$ (the standardised output of our preprocessing pipeline, $p = 46$) and the scores $y \in \mathbb{R}^n$. The Lasso (Tibshirani, 1996) estimates the coefficients by solving

$$
\hat\beta(\alpha) \;=\; \arg\min_{\beta_0,\,\beta}\; \frac{1}{2n}\,\lVert y - \beta_0\mathbf{1} - X\beta \rVert_2^2 \;+\; \alpha\,\lVert \beta \rVert_1,
\qquad \lVert \beta \rVert_1 = \sum_{j=1}^{p} |\beta_j| .
$$

- The first term is the usual least-squares loss (average squared error, halved for convenience).
- The second term is the **L1 penalty**. $\alpha \ge 0$ sets its strength: $\alpha = 0$ gives ordinary least squares, and a large $\alpha$ pushes every coefficient to zero. The intercept $\beta_0$ is not penalised.
- Because the features are standardised, the penalty treats all coefficients on the same scale. Without scaling, a feature measured in large units would be penalised less.

An equivalent **constrained** form: minimise the squared error subject to $\lVert\beta\rVert_1 \le t$, where each $\alpha$ corresponds to some budget $t$.

The objective is **convex** (a sum of a convex quadratic and a norm), so every local minimum is a global minimum. It is not differentiable where some $\beta_j = 0$, which is exactly what allows exact zeros.

## 2. Why the L1 norm produces exact zeros

### 2.1 Geometric view
In the constrained form, the solution is the first point where the elliptical contours of the squared-error loss (centred on the least-squares solution) touch the constraint region.
- For **Ridge** (L2, $\sum \beta_j^2 \le t$) the region is a disc (a sphere in $p$ dimensions). It is smooth, so the contact point generally has all coordinates non-zero.
- For the **Lasso** (L1, $\sum|\beta_j| \le t$) the region is a diamond (a cross-polytope) with **corners on the axes**. The ellipses usually touch it first at a corner or an edge, where some coordinates are **exactly zero**.

The more dimensions there are, the more corners and edges the region has, so sparse solutions become even more likely.

*(Figure to draw for the report: 2-D ellipses touching an L1 diamond versus an L2 circle.)*

### 2.2 Analytic view: soft-thresholding
Consider one coefficient $\beta_j$ with all the others fixed (this is what the **coordinate descent** algorithm used by scikit-learn does, cycling over $j$). Let $r^{(j)} = y - \beta_0 - \sum_{k\ne j} x_k\beta_k$ be the partial residual, and assume standardised columns, i.e. $\frac1n x_j^\top x_j = 1$. The one-dimensional problem is

$$
\min_{\beta_j}\; \frac{1}{2n}\lVert r^{(j)} - x_j\beta_j\rVert^2 + \alpha|\beta_j| ,
$$

with $z_j = \frac1n x_j^\top r^{(j)}$ (the least-squares coefficient of $x_j$ on the partial residual). The subgradient condition gives the closed-form solution

$$
\hat\beta_j \;=\; S(z_j, \alpha) \;=\; \operatorname{sign}(z_j)\,\big(|z_j| - \alpha\big)_+ =
\begin{cases}
z_j - \alpha & \text{if } z_j > \alpha\\
0 & \text{if } |z_j| \le \alpha\\
z_j + \alpha & \text{if } z_j < -\alpha
\end{cases}
$$

The **soft-thresholding operator** $S$ does two things:
1. if the feature's correlation with the current residual is weaker than $\alpha$ ($|z_j| \le \alpha$), the coefficient is set **exactly to 0**;
2. otherwise it is **shrunk** toward zero by exactly $\alpha$.

Ridge instead gives $\hat\beta_j = z_j/(1+\lambda)$ (with the Ridge penalty written as $\tfrac{\lambda}{2}\beta_j^2$): a proportional shrinkage that never reaches zero.

*Derivation sketch to rewrite:* for $\beta_j \ne 0$ the derivative is $-(z_j - \beta_j) + \alpha\,\mathrm{sign}(\beta_j) = 0$. At $\beta_j = 0$ the subdifferential of $|\beta_j|$ is the interval $[-1, 1]$, so $0$ is optimal if and only if $|z_j| \le \alpha$.

## 3. The regularisation path on our data

Since $\hat\beta_j = 0$ whenever $|z_j| \le \alpha$, all coefficients are zero for $\alpha \ge \alpha_{\max} = \max_j \frac1n |x_j^\top (y-\bar y)|$. As $\alpha$ decreases, features **enter** the model one at a time, in an order that reflects how strongly each feature explains what the features already in the model leave unexplained.

Figure `results/figures/m3_lasso_path.png` (notebook 03, section 7) shows this path on the 96,016 training wines:

- At $\alpha_{\max} \approx 1.75$ all coefficients are zero. The first features to enter are **log_price** and the **winery** encoding (together at the first grid point below $\alpha_{\max}$), then **region_1** and **designation** ($\alpha \approx 0.71$), **log_rel_price_country** ($\approx 0.48$), **wine_age** and **variety** ($\approx 0.20$) and **province** ($\approx 0.17$). The country and region_2 dummies only enter at much smaller $\alpha$.
- Reading: price and the producer's reputation carry most of the signal; geography only adds small corrections once they are in the model. This order reflects *conditional* usefulness (given the features already in), not marginal correlation.
- Coefficients are per standard deviation of each feature (standardised inputs). Near the end of the path, log_price (+0.97) and winery (+0.90) dominate, and non-vintage wines get −0.71.

**Choosing α.** The path itself is descriptive (computed once on the training set). The α used for prediction was chosen by grouped 5-fold cross-validation on MAE (notebook 03, section 2): the best value is $\alpha = 0.0003$, MAE $1.718 \pm 0.007$, which keeps **40 of 46** coefficients. The CV curve is almost flat for small $\alpha$: with 96,016 rows and 46 features there is little variance for the penalty to remove, so the Lasso barely selects. The **one-standard-error rule** (Hastie et al., 2009, §7.10) picks the largest $\alpha$ whose MAE stays within one standard deviation of the best. It gives $\alpha = 0.01$ with **17 features**, for an MAE of $1.723$ (only $0.005$ worse). This is the trade-off the Lasso offers: a much simpler, more interpretable model for a negligible loss in accuracy. Ridge (same MAE, 1.718) keeps all 46 features.

**Limits to mention.**
- When features are strongly correlated, the Lasso tends to keep one of them somewhat arbitrarily. ElasticNet (adding an L2 term) spreads the weight across the group.
- Lasso coefficients are biased toward zero (shrinkage). Refitting an unpenalised model on the selected features (the "relaxed Lasso") reduces this bias.
- A zero coefficient means "not needed given the other features", not "unrelated to the score".

## References
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society B*, 58(1), 267–288.
- Friedman, J., Hastie, T. & Tibshirani, R. (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software*, 33(1).
- Hastie, T., Tibshirani, R. & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §3.4.
