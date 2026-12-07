"""Reproducible index-based splitting without external ML dependencies."""

from collections.abc import Iterator

import numpy as np
import pandas as pd

from .preprocessing import validate_X_y, validate_y


def _validate_splits(n_splits: int, n_samples: int) -> None:
    if (
        not isinstance(n_splits, (int, np.integer))
        or isinstance(n_splits, bool)
        or not 2 <= n_splits <= n_samples
    ):
        raise ValueError("n_splits must be an integer between 2 and n_samples.")


class KFold:
    """Partition observations into disjoint, balanced validation folds.

    Parameters
    ----------
    n_splits : int, default=5
        Number of folds.
    shuffle : bool, default=True
        Shuffle indices before partitioning.
    random_state : int or None, default=None
        Seed for a local NumPy generator.

    Returns
    -------
    KFold
        Reusable splitter; an integer seed reproduces each split call.
    """

    def __init__(
        self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = None
    ) -> None:
        self.n_splits, self.shuffle, self.random_state = n_splits, shuffle, random_state

    def split(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield positional training and validation indices.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Observations; only the row count is used.
        y : pandas.Series or numpy.ndarray, optional
            Unused for ordinary K-fold.

        Returns
        -------
        iterator of tuple of numpy.ndarray
            Training and validation indices, without overlap.

        Raises
        ------
        ValueError
            If n_splits is invalid.
        """
        _validate_splits(self.n_splits, len(X))
        indices = np.arange(len(X))
        if self.shuffle:
            np.random.default_rng(self.random_state).shuffle(indices)
        for validation in np.array_split(indices, self.n_splits):
            yield np.setdiff1d(indices, validation), validation.copy()


class StratifiedKFold(KFold):
    """Balance each class across validation folds.

    Parameters
    ----------
    n_splits : int, default=5
        Every class must have at least this many observations.
    shuffle : bool, default=True
        Shuffle within each class.
    random_state : int or None, default=None
        Local generator seed.

    Returns
    -------
    StratifiedKFold
        Binary or multiclass label-aware splitter.
    """

    def split(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield folds with class counts differing by at most one.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Observations.
        y : pandas.Series or numpy.ndarray
            Class labels with matching length.

        Returns
        -------
        iterator of tuple of numpy.ndarray
            Disjoint training and validation indices.

        Raises
        ------
        ValueError
            If class counts, labels or n_splits are invalid.
        """
        _validate_splits(self.n_splits, len(X))
        if y is None:
            raise ValueError("Stratification requires y.")
        target = validate_y(y, len(X))
        classes, counts = np.unique(target, return_counts=True)
        if np.min(counts) < self.n_splits:
            raise ValueError("Every class needs at least n_splits samples.")
        rng = np.random.default_rng(self.random_state)
        folds = [[] for _ in range(self.n_splits)]
        offset = 0
        for label in classes:
            indices = np.flatnonzero(target == label)
            if self.shuffle:
                rng.shuffle(indices)
            for j, index in enumerate(indices):
                folds[(offset + j) % self.n_splits].append(index)
            offset = (offset + len(indices)) % self.n_splits
        all_indices = np.arange(len(X))
        for fold in folds:
            validation = np.array(sorted(fold), dtype=int)
            yield np.setdiff1d(all_indices, validation), validation


def train_test_split(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    test_size: float = 0.25,
    random_state: int | None = None,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | np.ndarray, pd.Series | np.ndarray]:
    """Split paired data reproducibly, preserving original row indices.

    Parameters
    ----------
    X : pandas.DataFrame
        Numeric observations.
    y : pandas.Series or numpy.ndarray
        Aligned targets.
    test_size : float, default=0.25
        Fraction in (0, 1); test counts are rounded up.
    random_state : int or None, default=None
        Local generator seed.
    stratify : bool, default=False
        Allocate at least one observation of every class to each partition.
        Per-class rounding may change the exact total test fraction.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test; target containers are preserved.

    Raises
    ------
    ValueError
        For invalid sizes, incompatible data or undersized classes.
    """
    _, target = validate_X_y(X, y)
    if not np.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1).")
    rng = np.random.default_rng(random_state)
    groups = (
        [np.flatnonzero(target == label) for label in np.unique(target)]
        if stratify
        else [np.arange(len(X))]
    )
    train, test = [], []
    for group in groups:
        rng.shuffle(group)
        count = int(np.ceil(len(group) * test_size))
        if count >= len(group):
            raise ValueError("Each partition must contain a sample from each group.")
        test.extend(group[:count])
        train.extend(group[count:])
    train, test = np.array(train), np.array(test)
    rng.shuffle(train)
    rng.shuffle(test)
    target_train = y.iloc[train].copy() if isinstance(y, pd.Series) else y[train].copy()
    target_test = y.iloc[test].copy() if isinstance(y, pd.Series) else y[test].copy()
    return X.iloc[train].copy(), X.iloc[test].copy(), target_train, target_test
