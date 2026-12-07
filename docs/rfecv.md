# Recursive Feature Elimination with Cross-Validation

## Definition and importance

RFE repeatedly fits an estimator and removes the least important variables. For these linear models, importance is \(|w_j|\) after standardizing the current training subset. Absolute and squared coefficients give the same removal order. A scaler is fitted anew for each model using only the current training rows; constant columns have scale one and become zero. Estimator coefficients must be a finite one-dimensional vector aligned with the current subset. The estimator must be independently deep-copyable and implement `fit`, `predict`, and `score`.

The package's models also own their training-only scaler, allowing standalone use. RFECV's outer scaler ensures comparable coefficient units for custom models too; the package models' second standardization is numerically redundant but does not expose validation rows.

## Fold-local feature paths

Each fold begins with **all** columns and constructs its own elimination path. No full-data ranking or fitted preprocessing enters those paths. Consequently, two folds can evaluate different subsets at the same feature count.

For candidate count k and fold f, let \(S_{fk}\) be the subset obtained from that fold's training rows. Select

\[
k^*=\mathop{\mathrm{argmax}}_k\frac{1}{F}\sum_{f=1}^F
\mathrm{score}(y_{V_f},\hat h_{fk}(X_{V_f,S_{fk}})).
\]

Counts are stored in ascending order, so exact mean-score ties favor the smallest candidate. There is no one-standard-error rule. Only counts encountered by removing `step` columns are evaluated; the minimum is always included.

```text
for each fold (training, validation):
    active = all columns
    while active count >= minimum:
        fit a fresh scaler and estimator on training[:, active]
        score validation[:, active] with the training scaler
        remove step least-important columns, stopping at minimum
average scores by candidate feature count
choose count with largest mean score (smallest count on exact ties)
repeat fresh RFE on all supplied training observations to that count
store final estimator, scaler, selected features and ranking
```

`cv` may be an integer or splitter object. Integer folds use stratification if the estimator provides `predict_proba`, otherwise K-fold. Every generated validation fold is disjoint, covers its rows once, and is isolated from its own training fold. Custom splitters must provide at least two folds whose validation sets partition the dataset exactly once. Repeated CV, overlapping validation windows and partial validation coverage are deliberately rejected.

## Scoring and outputs

All scores are maximized. Options are `accuracy`, binary `precision`, `recall`, `f1`, `r2`, `neg_mean_squared_error`, callable `(y_true, y_pred)`, or None for the estimator's score. Binary metrics use positive label 1 by default; wrap a callable to use another label. Nonfinite scores are rejected.

`cv_results_` contains `n_features`, `mean_test_score`, `std_test_score` (population standard deviation), and `split0_test_score`, etc. The standard deviation is descriptive, not a confidence interval. `fold_support_` records the feature names evaluated at each count in each fold. `support_` is aligned with original columns, and `n_features_` equals the final support size. Selected variables have rank 1. Variables eliminated together share a rank; earlier eliminations have larger ranks.

After fitting, `estimator_` expects `scaler_.transform(selector.transform(X))`. `transform` itself always returns original values, so downstream models can instead be independently fitted on selected training data.

## Complexity and limitations

With q candidate counts and F folds, fitting takes approximately `(F+1)q` estimator fits (the full-data path can stop earlier). More precisely sum each estimator cost over decreasing subset sizes. For iterative dense logistic fitting at dimension d and T iterations, gradient work is O(Tnd), plus the one-time spectral-norm computation per fit, O(nd min(n,d)); ordinary least squares has SVD cost O(nd min(n,d)). Memory is O(np + Fqp) including recorded subsets and index arrays, aside from numerical solver workspace.

Coefficient importance depends on the estimator and cannot capture arbitrary nonlinear interactions. Correlated variables can substitute for one another, producing unstable paths. Reusing the same CV scores to choose counts introduces selection optimism; use an untouched test set or nested outer validation to estimate final generalization. The notebook holds the test set outside all feature-count decisions.

Historical RFE reference: [Guyon et al. (2002)](https://doi.org/10.1023/A:1012487302797). This implementation uses least-squares/logistic estimators, not the paper's SVM implementation.
