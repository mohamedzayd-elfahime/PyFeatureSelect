"""Binary logistic regression using accelerated gradient optimization."""

import numpy as np
import pandas as pd

from ..utils._numerics import _logistic_solve, _nonnegative, _positive_int, _sigmoid
from ..utils.metrics import accuracy_score
from ..utils.preprocessing import StandardScaler, validate_X, validate_X_y


class LogisticRegression:
    """Binary logistic regression with optional L2 regularization.

    Parameters
    ----------
    l2 : float, default=0.01
        Weight of ||w|| squared / 2 on standardized coefficients.
    max_iter : int, default=3000
        Maximum accelerated gradient iterations.
    tol : float, default=1e-6
        Infinity-norm proximal gradient stopping tolerance.

    Returns
    -------
    LogisticRegression
        Unfitted model with training-only scaling and unpenalized intercept.

    Examples
    --------
    >>> X = pd.DataFrame({'x': [-2., -1., 1., 2.]})
    >>> LogisticRegression().fit(X, np.array(['a', 'a', 'b', 'b'])).predict(X)
    array(['a', 'a', 'b', 'b'], dtype='<U1')
    """

    def __init__(
        self, l2: float = 0.01, max_iter: int = 3000, tol: float = 1e-6
    ) -> None:
        self.l2, self.max_iter, self.tol = l2, max_iter, tol

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "LogisticRegression":
        """Minimize mean log loss plus L2 penalty with a Lipschitz step.

        Parameters
        ----------
        X : pandas.DataFrame
            Numeric training rows.
        y : pandas.Series or numpy.ndarray
            Exactly two distinct class labels.

        Returns
        -------
        LogisticRegression
            Self with original-unit coef_, intercept_, classes_, n_iter_,
            converged_, objective_history_, and optimality_.

        Raises
        ------
        ValueError
            If data, class count or optimization parameters are invalid.
        """
        _, target = validate_X_y(X, y)
        _positive_int(self.max_iter, "max_iter")
        _nonnegative(self.l2, "l2")
        _nonnegative(self.tol, "tol", positive=True)
        classes = np.unique(target)
        if len(classes) != 2:
            raise ValueError("LogisticRegression requires exactly two classes.")
        self.classes_ = classes
        self.feature_names_ = X.columns.copy()
        self.n_features_in_ = X.shape[1]
        self.scaler_ = StandardScaler().fit(X)
        design = self.scaler_.transform(X).to_numpy()
        result = _logistic_solve(
            design,
            (target == classes[1]).astype(float),
            0.0,
            self.l2,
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
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Compute probabilities in sorted classes_ order.

        Parameters
        ----------
        X : pandas.DataFrame
            Observations with the fitted schema.

        Returns
        -------
        numpy.ndarray
            Shape (n_samples, 2); rows sum to one.

        Raises
        ------
        ValueError
            If unfitted or input is invalid.
        """
        if not hasattr(self, "coef_"):
            raise ValueError("Fit the model first.")
        probability = _sigmoid(
            validate_X(X, self.feature_names_) @ self.coef_ + self.intercept_
        )
        return np.column_stack([1 - probability, probability])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class labels, using threshold 0.5 for classes_[1].

        Parameters
        ----------
        X : pandas.DataFrame
            Evaluation observations.

        Returns
        -------
        numpy.ndarray
            Predicted original class labels.

        Raises
        ------
        ValueError
            If input values, dimensions or fitted state are invalid.
        """
        probabilities = self.predict_proba(X)
        return self.classes_[(probabilities[:, 1] >= 0.5).astype(int)]

    def score(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> float:
        """Compute evaluation accuracy.

        Parameters
        ----------
        X : pandas.DataFrame
            Evaluation observations.
        y : pandas.Series or numpy.ndarray
            True labels.

        Returns
        -------
        float
            Fraction correctly classified.

        Raises
        ------
        ValueError
            If input values, dimensions or fitted state are invalid.
        """
        _, target = validate_X_y(X, y)
        return accuracy_score(target, self.predict(X))
