# Models, validation, splitting and metrics

## Data contract

`validate_X` requires a nonempty DataFrame with unique labels and finite real numeric columns. Complex, string, missing and infinite feature values are rejected. `validate_y` requires a nonempty one-dimensional Series or ndarray, matching the number of rows, without missing/infinite values. Regression converts targets to float and rejects nonnumeric values. Binary logistic models require exactly two distinct labels, including string labels. Label types must be mutually comparable by NumPy sorting (do not mix unrelated label types).

`validate_X_y` also requires matching Series indices to prevent silent row misalignment. Arrays are positional. Column names can be any valid pandas hashable labels. Prediction and transformation require exactly the fitted column names in the same order. Output transformations are copies with original indices.

## Population standardization

\[
\mu_j=\frac1n\sum_i x_{ij},\quad
s_j=\sqrt{\frac1n\sum_i(x_{ij}-\mu_j)^2},\quad
z_{ij}=(x_{ij}-\mu_j)/s_j.
\]

Zero scales are replaced by one. Training constants become zero. If a constant training column changes at test time, the stored mean and unit scale still apply; no test values alter fitted parameters. `StandardScaler.fit` estimates parameters; `transform` uses stored parameters only. The selectors return original input units rather than scaled values.

## Standalone models

`LinearRegression` minimizes squared error using `np.linalg.lstsq`, an SVD-backed numerical linear algebra primitive, without forming/inverting the ill-conditioned normal equations. With an intercept, center features and targets and optionally scale features. With `fit_intercept=False`, fit the raw design without centering/scaling, and return intercept zero. Rank-deficient designs have a valid least-squares prediction; coefficient uniqueness is not promised. Report `rank_` and `singular_values_` for diagnostics. It is a direct solve, so `n_iter_=1` and `converged_=True` on successful completion.

`LogisticRegression` fits binary mean log loss plus `l2 * ||w||² / 2` on training-standardized features. Its intercept is unpenalized. Accelerated gradient uses the spectral Lipschitz step and an absolute gradient mapping tolerance. Default positive L2 regularization promotes a finite solution under separation. See [the sparse model derivation](lasso.md) for the shared optimizer. `predict_proba` returns two columns in sorted `classes_` order, and `predict` uses probability >=0.5 for the second class. `score` is accuracy for logistic regression and R² for least squares. All reported coefficients are in original units.

## Splits

`KFold` balances validation sizes with `np.array_split`; `StratifiedKFold` distributes each class round-robin with a rotating offset, balancing both class counts and overall sizes. Require `2 <= n_splits <= n_samples`; every class needs at least `n_splits` observations for stratified folds. Integer seeds recreate identical splits at every call. Local generators do not mutate NumPy's global RNG state. `shuffle=False` gives deterministic input-order assignments.

`train_test_split` shuffles positional indices and preserves row labels. Optional stratification rounds test counts up within each class, requires a sample of every class in both partitions, and can differ slightly from the requested global fraction. It never fits preprocessing. Its output order is X_train, X_test, y_train, y_test. K-fold splitting costs approximately O(F n log n) with the current `setdiff1d` implementation; train/test splitting costs O(n) apart from class grouping/sorting.

## Metric definitions and edge cases

| Metric | Definition | Edge case |
| --- | --- | --- |
| Accuracy | correct / n | Any comparable class count supported |
| Precision | TP / (TP+FP) | Zero if denominator is zero |
| Recall | TP / (TP+FN) | Zero if denominator is zero |
| F1 | 2TP / (2TP+FP+FN) | Zero if denominator is zero |
| Mean squared error | sum((y-pred)²) / n | Numeric targets required |
| R² | 1 - SSE/SST | At least two samples; constant targets give 1 for exact prediction, otherwise 0 |

Precision, recall and F1 are binary with `pos_label=1` by default. More than two labels in the union of truth/predictions are rejected. With two labels, the positive label must belong to that union; a single negative-only label yields the defined zero ratios. All metrics reject empty, missing, infinite or incompatible vectors. R² can be negative. Metrics interpret input vectors positionally. Each computation takes O(n), except binary label validation uses a set of observed labels. No averaging mode or sample weights are implemented.
