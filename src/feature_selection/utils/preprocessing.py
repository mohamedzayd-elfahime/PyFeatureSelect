"""Strict validation and training-only population standardization."""

import numpy as np
import pandas as pd
from pandas.api.types import is_complex_dtype, is_numeric_dtype


def validate_X(X: pd.DataFrame, feature_names: pd.Index | None = None) -> np.ndarray:
    """Validate a real numeric design matrix.

    Parameters
    ----------
    X : pandas.DataFrame
        Nonempty finite data with unique column names.
    feature_names : pandas.Index, optional
        Required names in required order.

    Returns
    -------
    numpy.ndarray
        Independent floating point matrix.

    Raises
    ------
    TypeError
        For unsupported containers, nonnumeric or complex columns.
    ValueError
        For empty data, duplicate labels, nonfinite values or schema changes.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if 0 in X.shape or not X.columns.is_unique:
        raise ValueError("X must be nonempty with unique feature names.")
    if feature_names is not None and not X.columns.equals(feature_names):
        raise ValueError("Columns must match fitted names and order.")
    if any(not is_numeric_dtype(t) or is_complex_dtype(t) for t in X.dtypes):
        raise TypeError("Feature columns must be real numeric values.")
    values = X.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("X contains missing or infinite values.")
    return values


def validate_y(y: pd.Series | np.ndarray, n_samples: int) -> np.ndarray:
    """Validate targets without changing class labels.

    Parameters
    ----------
    y : pandas.Series or numpy.ndarray
        Numeric or string targets.
    n_samples : int
        Required length.

    Returns
    -------
    numpy.ndarray
        Independent one-dimensional vector.

    Raises
    ------
    TypeError
        For unsupported containers or complex values.
    ValueError
        For invalid shape, length, missing or infinite values.
    """
    if not isinstance(y, (pd.Series, np.ndarray)):
        raise TypeError("y must be a Series or NumPy array.")
    target = np.asarray(y)
    if target.ndim != 1 or len(target) != n_samples or n_samples == 0:
        raise ValueError("y must be one-dimensional and match X rows.")
    if np.iscomplexobj(target):
        raise TypeError("Complex targets are unsupported.")
    if pd.isna(target).any():
        raise ValueError("y contains missing values.")
    if any(isinstance(v, (float, np.floating)) and not np.isfinite(v) for v in target):
        raise ValueError("y contains infinite values.")
    return target.copy()


def validate_X_y(
    X: pd.DataFrame, y: pd.Series | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate paired data, requiring exact Series index alignment.

    Parameters
    ----------
    X : pandas.DataFrame
        Real numeric observations.
    y : pandas.Series or numpy.ndarray
        Targets; arrays are positional.

    Returns
    -------
    tuple of numpy.ndarray
        Matrix and target vector.

    Raises
    ------
    ValueError
        If values, lengths or Series indices are invalid.
    TypeError
        For unsupported data containers or types.
    """
    values = validate_X(X)
    target = validate_y(y, len(X))
    if isinstance(y, pd.Series) and not y.index.equals(X.index):
        raise ValueError("Series target index must match X.index exactly.")
    return values, target


class StandardScaler:
    """Population standardization, with unit scale for constant columns.

    Parameters
    ----------
    None

    Returns
    -------
    StandardScaler
        Unfitted scaler.
    """

    def fit(self, X: pd.DataFrame) -> "StandardScaler":
        """Estimate training means and standard deviations (ddof=0).

        Parameters
        ----------
        X : pandas.DataFrame
            Training rows only.

        Returns
        -------
        StandardScaler
            Self with mean_, scale_, and constant_mask_.

        Raises
        ------
        ValueError
            If observations are invalid.
        """
        values = validate_X(X)
        self.feature_names_ = X.columns.copy()
        self.mean_ = values.mean(axis=0)
        scale = values.std(axis=0)
        self.constant_mask_ = scale == 0
        self.scale_ = np.where(self.constant_mask_, 1.0, scale)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply z = (x - training_mean) / training_scale.

        Parameters
        ----------
        X : pandas.DataFrame
            Rows matching the training schema.

        Returns
        -------
        pandas.DataFrame
            Scaled data with preserved index and columns.

        Raises
        ------
        ValueError
            If unfitted or data/schema are invalid.
        """
        if not hasattr(self, "mean_"):
            raise ValueError("Fit the scaler first.")
        values = validate_X(X, self.feature_names_)
        return pd.DataFrame(
            (values - self.mean_) / self.scale_, index=X.index, columns=X.columns
        )

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Estimate parameters and scale training data.

        Parameters
        ----------
        X : pandas.DataFrame
            Training observations.

        Returns
        -------
        pandas.DataFrame
            Scaled training observations.

        Raises
        ------
        ValueError
            If input values, dimensions or fitted state are invalid.
        """
        return self.fit(X).transform(X)
