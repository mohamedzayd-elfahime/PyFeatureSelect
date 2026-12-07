"""L1 logistic feature selection, distinct from squared-loss LASSO."""

import numpy as np
import pandas as pd

from ..base import BaseSelector
from ..utils._numerics import _logistic_solve, _nonnegative, _positive_int
from ..utils.preprocessing import StandardScaler


class L1LogisticSelector(BaseSelector):
    """Select binary-classification features with proximal L1 logistic fitting.

    Parameters
    ----------
    alpha : float, default=0.05
        L1 penalty weight on standardized coefficients in mean log loss.
    max_iter : int, default=5000
        Maximum accelerated proximal gradient iterations.
    tol : float, default=1e-6
        Absolute infinity-norm proximal gradient mapping tolerance.
    selection_tol : float, default=1e-8
        Minimum absolute standardized coefficient to keep.

    Returns
    -------
    L1LogisticSelector
        Unfitted selector with an unpenalized intercept.

    Examples
    --------
    >>> X = pd.DataFrame({'x': [-2., -1., 1., 2.], 'c': [1.]*4})
    >>> L1LogisticSelector().fit(X, np.array([0, 0, 1, 1])).get_feature_names_out()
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

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "L1LogisticSelector":
        """Minimize mean logistic loss + alpha ||w||_1 using FISTA.

        Parameters
        ----------
        X : pandas.DataFrame
            Numeric training observations.
        y : pandas.Series or numpy.ndarray
            Exactly two distinct class labels.

        Returns
        -------
        L1LogisticSelector
            Self with coef_, intercept_, coef_standardized_, classes_, scaler_,
            n_iter_, converged_, optimality_, and objective_history_.

        Raises
        ------
        ValueError
            For invalid data, parameters or class counts.
        """
        target = self._initialize(X, y)
        _positive_int(self.max_iter, "max_iter")
        _nonnegative(self.alpha, "alpha")
        _nonnegative(self.tol, "tol", positive=True)
        _nonnegative(self.selection_tol, "selection_tol")
        classes = np.unique(target)
        if len(classes) != 2:
            raise ValueError("L1 logistic selection requires exactly two classes.")
        self.classes_ = classes
        self.scaler_ = StandardScaler().fit(X)
        design = self.scaler_.transform(X).to_numpy()
        result = _logistic_solve(
            design,
            (target == classes[1]).astype(float),
            self.alpha,
            0.0,
            self.max_iter,
            self.tol,
        )
        (
            weights,
            intercept,
            self.n_iter_,
            self.converged_,
            self.objective_history_,
            self.optimality_,
        ) = result
        self.coef_standardized_ = weights
        self.coef_ = weights / self.scaler_.scale_
        self.intercept_ = float(intercept - self.scaler_.mean_ @ self.coef_)
        self._finish(np.flatnonzero(np.abs(weights) > self.selection_tol))
        return self
