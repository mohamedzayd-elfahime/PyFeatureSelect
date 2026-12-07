"""Classical LASSO regression via cyclic coordinate descent."""

import warnings

import numpy as np
import pandas as pd

from ..base import BaseSelector
from ..utils._numerics import _nonnegative, _numeric_target, _positive_int, _soft
from ..utils.preprocessing import StandardScaler


def soft_threshold(value: float | np.ndarray, threshold: float) -> float | np.ndarray:
    """Apply S(a, t) = sign(a) max(|a| - t, 0), the L1 proximal operator.

    Parameters
    ----------
    value : float or numpy.ndarray
        Finite input value(s).
    threshold : float
        Finite nonnegative shrinkage threshold.

    Returns
    -------
    float or numpy.ndarray
        Thresholded values, preserving scalar versus array form.

    Raises
    ------
    ValueError
        If values or threshold are invalid.
    """
    _nonnegative(threshold, "threshold")
    array = np.asarray(value, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Values must be finite.")
    result = _soft(array, threshold)
    return float(result) if result.ndim == 0 else result


class LassoSelector(BaseSelector):
    """Select nonzero coefficients of classical squared-loss LASSO.

    Parameters
    ----------
    alpha : float, default=0.05
        L1 weight in ||y - Z w - b|| squared / (2n) + alpha ||w||_1.
    max_iter : int, default=5000
        Maximum complete coordinate sweeps.
    tol : float, default=1e-6
        Absolute infinity-norm KKT residual tolerance.
    selection_tol : float, default=1e-8
        Keep standardized coefficients with absolute value above this value.

    Returns
    -------
    LassoSelector
        Unfitted regression selector. Intercept is always unpenalized.
        This is a regression method, not logistic regression.

    Examples
    --------
    >>> X = pd.DataFrame({'x': [-1., 0., 1.], 'c': [1., 1., 1.]})
    >>> LassoSelector(alpha=0.1).fit(X, np.array([-2., 0., 2.])).get_feature_names_out()
    ['x']
    """

    def __init__(
        self,
        alpha: float = 0.05,
        max_iter: int = 5000,
        tol: float = 1e-6,
        selection_tol: float = 1e-8,
    ) -> None:
        super().__init__()
        self.alpha, self.max_iter, self.tol = alpha, max_iter, tol
        self.selection_tol = selection_tol

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "LassoSelector":
        """Fit cyclic updates w_j = S(Z_j.T residual/n, alpha)/mean(Z_j**2).

        Parameters
        ----------
        X : pandas.DataFrame
            Finite real numeric training features.
        y : pandas.Series or numpy.ndarray
            Continuous regression targets.

        Returns
        -------
        LassoSelector
            Self with original-unit coef_, intercept_, coef_standardized_,
            n_iter_, converged_, optimality_, objective_history_, and scaler_.

        Raises
        ------
        ValueError
            For invalid data or optimization parameters.
        """
        target = _numeric_target(self._initialize(X, y))
        _nonnegative(self.alpha, "alpha")
        _nonnegative(self.tol, "tol", positive=True)
        _nonnegative(self.selection_tol, "selection_tol")
        _positive_int(self.max_iter, "max_iter")
        self.scaler_ = StandardScaler().fit(X)
        design = self.scaler_.transform(X).to_numpy()
        target_mean = target.mean()
        centered = target - target_mean
        weights = np.zeros(X.shape[1])
        residual = centered.copy()
        squared_norm = np.mean(design**2, axis=0)
        history = []
        self.converged_ = False
        for iteration in range(1, self.max_iter + 1):
            for j in range(X.shape[1]):
                if squared_norm[j] == 0:
                    continue
                residual += design[:, j] * weights[j]
                correlation = design[:, j] @ residual / len(X)
                weights[j] = (
                    _soft(np.asarray(correlation), self.alpha) / squared_norm[j]
                )
                residual -= design[:, j] * weights[j]
            gradient = -(design.T @ residual) / len(X)
            violation = np.maximum(np.abs(gradient) - self.alpha, 0)
            nonzero = weights != 0
            violation[nonzero] = np.abs(
                gradient[nonzero] + self.alpha * np.sign(weights[nonzero])
            )
            self.optimality_ = float(np.max(violation))
            history.append(
                float(np.mean(residual**2) / 2 + self.alpha * np.abs(weights).sum())
            )
            if self.optimality_ <= self.tol:
                self.converged_ = True
                break
        self.n_iter_ = iteration
        self.objective_history_ = history
        self.coef_standardized_ = weights
        self.coef_ = weights / self.scaler_.scale_
        self.intercept_ = float(target_mean - self.scaler_.mean_ @ self.coef_)
        if not self.converged_:
            warnings.warn(
                "LASSO reached max_iter before convergence.",
                RuntimeWarning,
                stacklevel=2,
            )
        self._finish(np.flatnonzero(np.abs(weights) > self.selection_tol))
        return self
