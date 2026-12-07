# Classical LASSO and L1 logistic selection

## Classical squared-loss regression

`LassoSelector` minimizes

\[
\min_{w,b}\;\frac{1}{2n}\|y-b\mathbf{1}-Zw\|_2^2+\alpha\sum_j|w_j|.
\]

Fit population means \(\mu_j\) and standard deviations \(s_j\) on training rows. Replace zero scales by one. With \(Z_j=(X_j-\mu_j)/s_j\), every column has zero mean, so the optimal unpenalized intercept in standardized coordinates is \(b=\bar y\). Center y and optimize w only. Original-unit parameters are

\[
\beta_j=w_j/s_j,\qquad \beta_0=\bar y-\sum_j\mu_j\beta_j.
\]

The penalty is on standardized coefficients; changing feature units does not change the intended selection rule. The normalization `1/(2n)` means alpha is not multiplied by n.

## Coordinate descent derivation

Maintain residual \(r=y-\bar y-Zw\). When updating coordinate j, add its current contribution back to obtain the partial residual \(r_{-j}\). Let

\[
\rho_j=Z_j^T r_{-j}/n,\quad a_j=Z_j^TZ_j/n.
\]

Then

\[
w_j\leftarrow S(\rho_j,\alpha)/a_j,\qquad
S(t,\alpha)=\mathrm{sign}(t)\max(|t|-\alpha,0).
\]

Skip zero-norm columns and keep their coefficient zero. Subtract the updated contribution to restore the full residual. Each exact coordinate update cannot increase the convex objective except for floating point noise.

```text
scale X on training rows; center y
weights = 0; residual = centered y
for at most max_iter sweeps:
    for each nonconstant column:
        residual += column * old weight
        weight = soft_threshold(column.T @ residual / n, alpha) / norm
        residual -= column * new weight
    compute objective and KKT residual
    stop if maximum KKT violation <= tol
convert coefficients and intercept to original units
select |standardized weight| > selection_tol
```

For gradient \(g=-Z^Tr/n\), KKT conditions require

\[
g_j+\alpha\,\mathrm{sign}(w_j)=0\quad(w_j\ne0),\qquad
|g_j|\le\alpha\quad(w_j=0).
\]

`optimality_` is the maximum absolute violation; `tol` is an absolute tolerance on that residual, not merely a change in coefficients. Expose `coef_standardized_`, original-unit `coef_`, `intercept_`, `scaler_`, `objective_history_`, `n_iter_`, `converged_`. Nonconvergence emits a RuntimeWarning; coefficients remain available for inspection. There is no automatic warm start or alpha search.

## L1 logistic classification

`L1LogisticSelector` uses exactly two sorted classes, mapping `classes_[1]` to 1. Its objective is

\[
\min_{w,b}\frac1n\sum_i[\log(1+e^{z_i^Tw+b})-y_i(z_i^Tw+b)]
+\alpha\|w\|_1.
\]

This differs from classical LASSO: binary log loss replaces squared residuals. Stable `logaddexp` and a sign-aware sigmoid avoid direct exponentiation overflow. Fit an unpenalized intercept alongside w. For augmented design \(A=[Z,\mathbf1]\), a global gradient Lipschitz constant is \(L=\|A\|_2^2/(4n)\). The solver uses step \(1/L\), soft thresholds only weights, and applies FISTA acceleration:

\[
u^{t+1}=\mathrm{prox}_{\eta\alpha\|\cdot\|_1}(v^t-\eta\nabla f(v^t)),
\quad t_{k+1}=(1+\sqrt{1+4t_k^2})/2.
\]

The intercept coordinate is exempt from thresholding. Extrapolate with momentum `(t_k-1)/t_{k+1}`. Convergence uses the infinity norm of the proximal gradient mapping evaluated at the actual iterate, including its intercept. FISTA objective values need not decrease at every iteration; they are recorded honestly. The standalone `LogisticRegression` reuses the optimizer with alpha=0 and optional L2 curvature added to L.

## Selection, complexity and limitations

Both selectors retain standardized coefficients only when `abs(w) > selection_tol` (default 1e-8). This is independent of optimizer tolerance. Zero support is valid, for example with sufficiently large alpha or a constant regression target. Classification with only one class is rejected. Alpha must be finite and nonnegative; max_iter must be a positive integer; tol must be positive. Alpha=0 removes the penalty and does not guarantee sparsity.

Coordinate descent costs O(Tnp) and O(np+n+p+T) memory for T sweeps including recorded objectives. Logistic fitting costs O(Tnp) for gradients plus O(np min(n,p)) for the initial dense spectral norm; storage is O(np+n+p+T) apart from SVD workspace.

Convexity guarantees a global objective minimum when attained, but correlated columns can produce nonunique LASSO coefficients. L1 penalties may discard interchangeable relevant predictors. Unregularized logistic regression on separable data has no finite optimum; max_iter and diagnostics matter. These are dense, binary/single-output implementations, without weighted samples, regularization paths, multiclass optimization or sparse matrix support.

References: [Tibshirani (1996)](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x), [Friedman, Hastie & Tibshirani (2010)](https://doi.org/10.18637/jss.v033.i01), [Beck & Teboulle (2009)](https://doi.org/10.1137/080716542).
