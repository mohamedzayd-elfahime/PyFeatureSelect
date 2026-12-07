# Feature selection from scratch

A small, modular Python package for supervised feature selection, implemented with **NumPy and pandas only**. It contains no scikit-learn imports or external machine-learning implementations. Python 3.10+ is required.

| Family | Selector | Criterion / optimizer |
| --- | --- | --- |
| Filter | `MRMR` | Discretized mutual information difference (MID) |
| Wrapper | `RFECV` | Fold-local recursive elimination with cross-validation |
| Embedded regression | `LassoSelector` | Squared loss + L1, cyclic coordinate descent |
| Embedded classification | `L1LogisticSelector` | Binary log loss + L1, accelerated proximal gradient |

Standalone `LinearRegression` and binary `LogisticRegression`, validation, standardization, K-fold/stratified K-fold, train/test splitting, information estimates, and six evaluation metrics are included.

The [French package report (PDF)](docs/Rapport_package_PyFeatureSelect.pdf) presents the architecture, mathematical foundations, pseudocode, public API, and verification of the package.

## Installation

From the project directory:

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test,benchmark]"
python -m pytest -v
```

For runtime dependencies only, use `python -m pip install -e .`. `requirements.txt` installs the local project with test and notebook extras. Build isolation requires network access to obtain setuptools; offline installations can use `--no-build-isolation` if setuptools >=77 is already installed.

## Quick start

```python
import numpy as np
import pandas as pd
from feature_selection.filter import MRMR
from feature_selection.models import LogisticRegression
from feature_selection.utils import train_test_split

rng = np.random.default_rng(42)
X = pd.DataFrame(rng.normal(size=(200, 12)), columns=[f"x{i}" for i in range(12)])
y = (2 * X.x0 - X.x1 > 0).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, stratify=True
)
selector = MRMR(n_features=4)
X_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)
model = LogisticRegression().fit(X_selected, y_train)
print(selector.get_feature_names_out())
print(model.score(X_test_selected, y_test))
```

## Other selectors and models

```python
from feature_selection.wrapper import RFECV
from feature_selection.embedded import LassoSelector, L1LogisticSelector
from feature_selection.models import LinearRegression

wrapper = RFECV(
    estimator=LogisticRegression(), cv=5, scoring="accuracy",
    step=2, min_features_to_select=2, random_state=42,
).fit(X_train, y_train)
print(wrapper.cv_results_, wrapper.ranking_)

# Squared-loss regression, using a continuous target:
continuous_y = 3 * X_train.x0 - 2 * X_train.x1
lasso = LassoSelector(alpha=0.05, max_iter=5000, tol=1e-6).fit(
    X_train, continuous_y
)
print(lasso.coef_, lasso.n_iter_, lasso.converged_, lasso.optimality_)

# Classification uses a distinct loss and class:
sparse_classifier = L1LogisticSelector(alpha=0.05).fit(X_train, y_train)
regressor = LinearRegression().fit(X_train, continuous_y)
```

All selectors implement `fit`, `transform`, `fit_transform`, `get_support`, and `get_feature_names_out`. They expose `feature_names_`, `selected_features_`, `n_features_in_`, `n_features_out_`, and `support_`. `get_support()` follows original column order; `MRMR.transform()` follows greedy selection order. Other selectors preserve original feature order. Returned masks, name lists and DataFrames are independent copies.

Inputs must be finite real numeric DataFrames with unique names. Targets are Series or one-dimensional arrays. Series indices must exactly match the DataFrame; arrays are positional. Transformation requires the same full column schema and order, including unselected columns. No values or rows are silently imputed/dropped. Invalid input and unfitted use raise clear exceptions. Sparse selectors may select **zero** columns; handle this explicitly when fitting a downstream model.

## Mathematical foundations

mRMR selects the next feature maximizing

\[
I(X_j;Y)-\frac{1}{|S|}\sum_{k\in S} I(X_j;X_k).
\]

MI is estimated from discretized empirical probabilities in nats. The first feature maximizes relevance alone. Classification labels are preserved; set `task="regression"` to discretize a continuous target.

RFECV independently scales and eliminates inside each fold, using absolute model coefficients on standardized features. It maximizes the mean validation score, favors fewer features on exact ties, and then repeats RFE on the complete training set. The full-data ranking is never used to choose subsets inside validation folds.

Classical LASSO minimizes

\[
\frac{\|y-b-Zw\|_2^2}{2n}+\alpha\|w\|_1,
\]

with centered, standardized training features `Z`, an unpenalized intercept, and soft-threshold coordinate updates. Binary L1 logistic selection replaces squared loss with mean logistic loss. Both select standardized coefficients with absolute magnitude greater than `selection_tol=1e-8`; reported `coef_` and `intercept_` are in original units. Convergence is checked through KKT/proximal gradient residuals; reaching `max_iter` emits a `RuntimeWarning` and leaves `converged_=False`.

Detailed derivations, pseudocode, complexity, edge cases and assumptions: [mRMR](docs/mrmr.md), [RFECV](docs/rfecv.md), [LASSO and L1 logistic](docs/lasso.md), [models and utilities](docs/utilities.md).

## Experimental benchmark

Open [examples/benchmark.ipynb](examples/benchmark.ipynb) for the executed notebook, or run:

```bash
python examples/benchmark.py
```

The benchmark uses synthetic data with known causal signals and correlated proxies, plus the cached [UCI WDBC dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). The original 569-row, 30-feature dataset excludes the ID column from predictors. Attribution and download instructions are in [examples/data/README.md](examples/data/README.md).

Every method uses the same fixed stratified 75/25 split (seed 42) and the same downstream `LogisticRegression(l2=0.01)`. Selection and scaling see training rows only. Parameters are preset, without test-driven tuning. RFECV uses three training-only folds. Classical LASSO on a 0/1 target is included as an explicitly labeled squared-loss baseline alongside L1 logistic classification.

Measured outputs are in [comparison.csv](examples/results/comparison.csv), [selected_features.json](examples/results/selected_features.json) and [metadata.json](examples/results/metadata.json). They include feature counts, test accuracy/F1, selection wall time, training-set mean pairwise absolute correlation and MI, and mean pairwise Jaccard stability across three 80% training subsamples. Timings exclude downstream model fitting and stability resampling. Metadata records exact split indices and the source-file SHA-256. See [benchmark report](docs/benchmark.md) for the actual results and interpretation.

## Architecture

```text
src/feature_selection/
  __init__.py                 public selectors and models
  base.py                     common selector contract
  filter/mrmr.py              discrete MI and greedy MID
  wrapper/rfecv.py             fold-local elimination paths
  embedded/lasso.py           coordinate-descent regression
  embedded/logistic.py        proximal L1 logistic selection
  models/linear_regression.py SVD least squares
  models/logistic_regression.py binary logistic model
  utils/preprocessing.py      validation and training-only scaling
  utils/mutual_information.py empirical information estimates
  utils/cross_validation.py   splitters and train/test splitting
  utils/metrics.py            classification/regression metrics
  utils/_numerics.py          private optimization helpers
tests/                        mathematical and behavioral verification
examples/                     executed notebook, runner, data and results
docs/                         mathematical and experimental documentation
```

## Limitations

- Numeric features only; explicitly encode categorical features before use. Classification logistic models are binary. Precision, recall and F1 are binary with configurable `pos_label`; accuracy supports multiple classes.
- Discretized MI is sensitive to binning and sample size and has finite-sample upward bias. Pairwise mRMR cannot reliably recover purely synergistic signals such as XOR.
- RFECV is computationally expensive, evaluates only counts on its `step` path, and assumes one coefficient per input feature. It uses `deepcopy`, not a third-party estimator cloning protocol. Splitters must provide a complete, disjoint validation partition, so repeated/time-series CV are outside its contract.
- L1 methods can arbitrarily choose among correlated features. Zero L1 penalty need not give a sparse solution. Unregularized logistic fitting on separable data may not have a finite minimizer.
- Benchmark results describe one test split, not confidence intervals or general superiority. Stability has only three resamples and depends on subset size; correlated proxies can substitute for causal features. Raw empirical MI and mean pairwise correlation are descriptive measures, not bias-corrected estimates.
- NumPy/pandas runtime is the only numerical dependency; plotting and notebooks are optional. No sample weights, multiclass logistic optimization, sparse matrix support or automatic hyperparameter search is provided.

## References

- Peng, H., Long, F., & Ding, C. (2005). Feature selection based on mutual information: criteria of max-dependency, max-relevance, and min-redundancy. *IEEE TPAMI*, 27(8), 1226-1238. [DOI](https://doi.org/10.1109/TPAMI.2005.159).
- Guyon, I., Weston, J., Barnhill, S., & Vapnik, V. (2002). Gene Selection for Cancer Classification using Support Vector Machines. *Machine Learning*, 46, 389-422. [DOI](https://doi.org/10.1023/A:1012487302797). Historical RFE reference; this package uses linear/logistic coefficients rather than an SVM.
- Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *JRSS B*, 58(1), 267-288. [DOI](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x).
- Friedman, J., Hastie, T., & Tibshirani, R. (2010). Regularization Paths for Generalized Linear Models via Coordinate Descent. *JSS*, 33(1), 1-22. [DOI](https://doi.org/10.18637/jss.v033.i01).
- Beck, A., & Teboulle, M. (2009). A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems. *SIAM Journal on Imaging Sciences*, 2(1), 183-202. [DOI](https://doi.org/10.1137/080716542).

Code: MIT license. The cached WDBC data has its own CC BY 4.0 license and attribution.
