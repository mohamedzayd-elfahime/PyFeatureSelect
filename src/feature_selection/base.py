"""Shared DataFrame-preserving selector interface."""

from collections.abc import Hashable

import numpy as np
import pandas as pd

from .utils.preprocessing import validate_X, validate_X_y


class BaseSelector:
    """Base interface for supervised selectors.

    Parameters
    ----------
    None

    Returns
    -------
    BaseSelector
        Unfitted interface; subclasses implement fit.
    """

    def __init__(self) -> None:
        self.selected_features_: list[Hashable] | None = None

    def _initialize(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> np.ndarray:
        self.selected_features_ = None
        _, target = validate_X_y(X, y)
        self.feature_names_ = X.columns.copy()
        self.n_features_in_ = X.shape[1]
        return target

    def _finish(self, indices: list[int] | np.ndarray) -> None:
        self.selected_features_ = self.feature_names_[indices].tolist()
        self.n_features_out_ = len(indices)
        self.support_ = np.asarray(self.feature_names_.isin(self.selected_features_))

    def _check_fitted(self) -> None:
        if self.selected_features_ is None:
            raise ValueError("Call fit successfully before using the selector.")

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "BaseSelector":
        """Learn a subset in a subclass.

        Parameters
        ----------
        X : pandas.DataFrame
            Numeric training data.
        y : pandas.Series or numpy.ndarray
            Training targets.

        Returns
        -------
        BaseSelector
            Fitted selector.

        Raises
        ------
        NotImplementedError
            Always for the base interface.
        """
        raise NotImplementedError

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Copy selected columns, preserving row index and selection order.

        Parameters
        ----------
        X : pandas.DataFrame
            Data with exactly the fitted column names and order.

        Returns
        -------
        pandas.DataFrame
            Selected columns; sparse selectors may return zero columns.

        Raises
        ------
        ValueError
            If unfitted, or schema or values are invalid.
        TypeError
            If X is not a real numeric DataFrame.
        """
        self._check_fitted()
        validate_X(X, self.feature_names_)
        return X.loc[:, self.selected_features_].copy()

    def fit_transform(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> pd.DataFrame:
        """Fit and transform training data.

        Parameters
        ----------
        X : pandas.DataFrame
            Training observations.
        y : pandas.Series or numpy.ndarray
            Training targets.

        Returns
        -------
        pandas.DataFrame
            Selected training data.

        Raises
        ------
        ValueError
            If input data or parameters are invalid.
        """
        return self.fit(X, y).transform(X)

    def get_support(self) -> np.ndarray:
        """Return a mask aligned with the original columns.

        Parameters
        ----------
        None

        Returns
        -------
        numpy.ndarray
            Independent boolean mask.

        Raises
        ------
        ValueError
            If unfitted.
        """
        self._check_fitted()
        return self.support_.copy()

    def get_feature_names_out(self) -> list[Hashable]:
        """Return selected names in transformation order.

        Parameters
        ----------
        None

        Returns
        -------
        list
            Independent list of selected labels.

        Raises
        ------
        ValueError
            If unfitted.
        """
        self._check_fitted()
        return self.selected_features_.copy()
