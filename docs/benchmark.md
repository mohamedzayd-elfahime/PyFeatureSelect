# Executed benchmark report

Executed locally on December 7, 2026. The notebook contains seven executed code cells and no error outputs. Results below come directly from `examples/results/comparison.csv`; timings are the notebook run, not estimates.

## Protocol

Synthetic: 600 rows, 23 features, three direct signal variables, two correlated proxies and a constant. WDBC: 569 rows and 30 predictors. The split uses seed 42 with stratified per-class rounding (synthetic: 449 training / 151 test; WDBC: 426 training / 143 test). Every selector and downstream scaler fits training data only. A fresh package LogisticRegression(l2=0.01) evaluates every method.

Configurations: mRMR selects 8 features with 5 quantile bins; RFECV uses 3 stratified training folds, step 3, minimum 2 and accuracy; classical LASSO alpha=0.03; L1 logistic alpha=0.025. None were tuned against test results. Classical LASSO uses squared loss on a binary target and is explicitly distinguished from the classification-specific L1 logistic method.

## Actual measurements

| Dataset | Method | Features | Accuracy | F1 | Selection seconds | Mean abs. correlation | Mean MI (nats) | Jaccard stability |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic | Baseline | 23 | 0.947020 | 0.945205 | 0.000001 | 0.041625 | 0.025790 | 1.000000 |
| Synthetic | mRMR | 8 | 0.953642 | 0.952381 | 0.041518 | 0.033107 | 0.011079 | 0.659259 |
| Synthetic | RFECV | 5 | 0.953642 | 0.952381 | 0.299944 | 0.231319 | 0.260087 | 0.675926 |
| Synthetic | LASSO regression | 6 | 0.960265 | 0.958904 | 0.481742 | 0.181914 | 0.179486 | 0.809524 |
| Synthetic | L1 logistic | 6 | 0.960265 | 0.958904 | 0.084958 | 0.181914 | 0.179486 | 1.000000 |
| WDBC | Baseline | 30 | 0.972028 | 0.961538 | 0.000037 | 0.391751 | 0.197424 | 1.000000 |
| WDBC | mRMR | 8 | 0.965035 | 0.951456 | 0.087625 | 0.474718 | 0.217901 | 0.851852 |
| WDBC | RFECV | 18 | 0.972028 | 0.961538 | 5.192529 | 0.531760 | 0.326014 | 0.490058 |
| WDBC | LASSO regression | 6 | 0.958042 | 0.941176 | 0.062207 | 0.457939 | 0.186090 | 1.000000 |
| WDBC | L1 logistic | 7 | 0.965035 | 0.950495 | 0.176216 | 0.434038 | 0.177022 | 0.680556 |

![Measured comparison](../examples/results/comparison.png)

## Interpretation

On synthetic data, the full model scored 94.70% accuracy. mRMR and RFECV each scored 95.36%, while both embedded variants scored 96.03%. mRMR retained two direct signal names; its correlated proxies can substitute for direct predictors. RFECV and both embedded variants retained all three direct signal names. These small differences are measurements on one split, not statistically established gains.

On WDBC, RFECV matched the full model at 97.20% accuracy using 18 rather than 30 predictors. mRMR retained 8 at 96.50%, classical LASSO retained 6 at 95.80%, and L1 logistic retained 7 at 96.50%. RFECV took the most selection time here. The subsets with lower dimension did not uniformly have lower pairwise redundancy; the optimizers address different objectives.

Stability is mean pairwise Jaccard across three independent 80% training subsamples, with seeds 11, 22 and 33. Empty-pair supports have Jaccard 1. Baseline stability is necessarily 1 because all features are always retained. Selection size and correlated alternatives affect this statistic. It is not chance-corrected.

Redundancy is measured on training data only. MI uses five quantile bins and natural logs. Constants contribute zero correlation/MI. With fewer than two columns, mean redundancy is defined as zero. Selection timing excludes downstream model fitting, redundancy computation, and stability resampling; the baseline time is essentially bookkeeping. Hardware and system load affect timings.

## Reproduction and provenance

Run `python examples/benchmark.py` or execute `examples/benchmark.ipynb`. The notebook additionally demonstrates classical LASSO on a continuous regression target, checks exact MI identities, and plots coordinate-descent convergence. The saved CSV, selection names, plots and metadata are local artifacts; re-execution overwrites them.

`examples/results/metadata.json` stores exact split indices, Python/NumPy/pandas versions, configuration seeds and the original WDBC file SHA-256. `examples/data/README.md` supplies dataset attribution, CC BY 4.0 license and download instructions. The source data is cached so the benchmark can run without network access.

## Limits

There is one held-out split per dataset and only three stability resamples. No uncertainty intervals or formal significance claims are made. The RFECV chosen validation score is subject to count-selection optimism, so final performance is reported on the untouched test set. Hyperparameter tuning, if added, must remain inside training data or nested validation. Finite-sample MI has binning bias, and the generated synthetic task primarily favors linear signals. These results do not establish a universal ranking or a deployment recommendation.
