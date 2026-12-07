# Minimum Redundancy Maximum Relevance

## Probability model

For observed discrete states, estimate probabilities by relative counts:

\[
\hat p(a)=n_a/n,\quad \hat p(a,b)=n_{ab}/n.
\]

`marginal_probabilities` returns sorted observed-state probabilities. `joint_probabilities` returns a table over sorted observed labels, including zero cells for absent pairs. All logarithms are natural, so units are nats.

\[
H(X)=-\sum_a p(a)\log p(a),\quad
H(X,Y)=-\sum_{a,b}p(a,b)\log p(a,b),
\]
\[
I(X;Y)=\sum_{a,b:p(a,b)>0}p(a,b)\log\frac{p(a,b)}{p(a)p(b)}.
\]

Zero-probability terms contribute zero without evaluating log(0). Constant variables have zero entropy and zero MI with every target. Numerical roundoff below zero is clipped to zero.

## Discretization

Features are numeric and binned using quantile (default) or uniform edges, estimated using training observations only. Duplicate edges collapse; constant features get code zero. When the number of distinct values is at most `n_bins`, states are preserved exactly (also avoiding accidental collapse of binary features). Interior edge ties enter the upper bin. `n_bins >= 2` is the maximum bin count, not a guarantee of equal bin occupancy. Classification targets are not binned. Regression targets require `task="regression"` and use the same binning settings.

The selector only needs bins while fitting and returns original feature values when transforming. It therefore does not estimate bin edges on test data or transform test values into bins.

## MID selection

Let relevance \(r_j=I(X_j;Y)\) and redundancy \(d_{jk}=I(X_j;X_k)\). Starting with an empty selection \(S\), use

\[
J(j\mid S)=r_j-\frac{1}{|S|}\sum_{k\in S}d_{jk}.
\]

For an empty set, the criterion is relevance alone. The method is a greedy heuristic, not an exhaustive optimizer of joint dependency. Scores may be negative. Exact ties use original column order; even if all variables are constant, exactly the requested count is returned.

```text
validate X, y and configuration
bin each feature; optionally bin a continuous target
estimate all feature-target relevance values
S = []; running redundancy = 0
repeat until |S| = n_features:
    update redundancy against the last selected feature, if any
    score each unselected feature by relevance - average redundancy
    append the highest-scoring feature to S
return original columns in S order
```

`relevance_` is a Series indexed by feature labels; `scores_` holds the score at each selection step; `selection_order_` holds the greedy labels. `redundancy_` is a symmetric, lazily evaluated matrix: uncomputed pairs (including the diagonal) remain NaN, rather than falsely claiming zero redundancy.

## Complexity and assumptions

With n samples, p features and k selected features, at most O(pk) pairwise MI estimates are evaluated. The current `np.unique`-based count implementation costs approximately O(n log n) per pair; total O(pkn log n), plus bin estimation. Codes require O(np) memory and the diagnostic redundancy cache O(p²), even when k is small. Dense joint tables have at most `n_bins²` cells for feature pairs.

Histogram MI is sample-size and bin-count sensitive and generally upward biased. Continuous-target binning loses detail. Pairwise redundancy does not model higher-order synergy; XOR can have zero marginal relevance despite perfect joint prediction. Values are training-data estimates and should not be interpreted as causal effects.

Reference: [Peng, Long & Ding (2005)](https://doi.org/10.1109/TPAMI.2005.159).
