"""Ordinary least squares solved using an SVD-backed least-squares system."""

import numpy as np
import pandas as pd

from ..utils._numerics import _numeric_target
from ..utils.metrics import r2_score
from ..utils.preprocessing import StandardScaler, validate_X, validate_X_y


class LinearRegression:
    """Minimize ||y - Xw - b|| squared without regularization.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Estimate an unpenalized intercept.
    standardize : bool, default=True
        Center/scale features on training data when fitting an intercept.

    Returns
    -------
    LinearRegression
        Unfitted model. Coefficients are reported in original units.

    Examples
    --------
    >>> X = pd.DataFrame({'x': [0., 1., 2.]})
    >>> LinearRegression().fit(X, np.array([1., 3., 5.])).predict(X).round(5)
    array([1., 3., 5.])
    """

    def __init__(self, fit_intercept: bool = True, standardize: bool = True) -> None:
        self.fit_intercept = fit_intercept
        self.standardize = standardize

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "LinearRegression":
        """Solve centered least squares; SVD handles rank deficiency.

        Parameters
        ----------
        X : pandas.DataFrame
            Numeric training matrix.
        y : pandas.Series or numpy.ndarray
            Continuous targets.

        Returns
        -------
        LinearRegression
            Self with coef_, intercept_, rank_, and singular_values_.

        Raises
        ------
        ValueError
            For incompatible data or nonnumeric targets.
        """
        values, target = validate_X_y(X, y)
        target = _numeric_target(target)
        self.feature_names_ = X.columns.copy()
        self.n_features_in_ = X.shape[1]
        if self.fit_intercept:
            self.scaler_ = StandardScaler().fit(X)
            mean = self.scaler_.mean_
            scale = self.scaler_.scale_ if self.standardize else np.ones(X.shape[1])
            offset = float(target.mean())
        else:
            mean, scale, offset = np.zeros(X.shape[1]), np.ones(X.shape[1]), 0.0
        coefficients, _, rank, singular = np.linalg.lstsq(
            (values - mean) / scale, target - offset, rcond=None
        )
        self.coef_standardized_ = coefficients.copy()
        self.coef_ = coefficients / scale
        self.intercept_ = float(offset - mean @ self.coef_)
        self.rank_, self.singular_values_ = int(rank), singular
        self.n_iter_, self.converged_ = 1, True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict in original feature units.

        Parameters
        ----------
        X : pandas.DataFrame
            Data matching the fitted schema.

        Returns
        -------
        numpy.ndarray
            Continuous predictions.

        Raises
        ------
        ValueError
            If unfitted or data are invalid.
        """
        if not hasattr(self, "coef_"):
            raise ValueError("Fit the model first.")
        return validate_X(X, self.feature_names_) @ self.coef_ + self.intercept_

    def score(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> float:
        """Evaluate coefficient of determination.

        Parameters
        ----------
        X : pandas.DataFrame
            Evaluation observations.
        y : pandas.Series or numpy.ndarray
            Continuous targets.

        Returns
        -------
        float
            R squared, with constant-target behavior defined in metrics.

        Raises
        ------
        ValueError
            If input values, dimensions or fitted state are invalid.
        """
        _, target = validate_X_y(X, y)
        return r2_score(target, self.predict(X))
