"""Greedy minimum redundancy maximum relevance using MID."""

import numpy as np
import pandas as pd

from ..base import BaseSelector
from ..utils.mutual_information import discretize, mutual_information


class MRMR(BaseSelector):
    """Greedily maximize relevance minus average selected-feature redundancy.

    Parameters
    ----------
    n_features : int, default=10
        Number of features to select.
    n_bins : int, default=5
        Maximum discretization bins.
    strategy : {'quantile', 'uniform'}, default='quantile'
        Feature binning strategy.
    task : {'classification', 'regression'}, default='classification'
        Classification preserves target labels; regression bins the target.

    Returns
    -------
    MRMR
        Unfitted selector.

    Examples
    --------
    >>> X = pd.DataFrame({'signal': [0, 0, 1, 1], 'constant': [1]*4})
    >>> MRMR(n_features=1).fit(X, np.array([0, 0, 1, 1])).get_feature_names_out()
    ['signal']
    """

    def __init__(
        self,
        n_features: int = 10,
        n_bins: int = 5,
        strategy: str = "quantile",
        task: str = "classification",
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_bins = n_bins
        self.strategy = strategy
        self.task = task

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "MRMR":
        """Estimate MI and select sequentially, breaking ties by column order.

        Parameters
        ----------
        X : pandas.DataFrame
            Finite numeric training observations.
        y : pandas.Series or numpy.ndarray
            Class labels or continuous regression target.

        Returns
        -------
        MRMR
            Self with relevance_, scores_, selection_order_, and redundancy_.
            scores_ contains the MID value at each selection step.

        Raises
        ------
        ValueError
            If data, task or discretization parameters are invalid.
        """
        target = self._initialize(X, y)
        if (
            not isinstance(self.n_features, (int, np.integer))
            or isinstance(self.n_features, bool)
            or not 1 <= self.n_features <= X.shape[1]
        ):
            raise ValueError("n_features must be an integer in [1, n_columns].")
        if self.task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression.")
        codes = [
            discretize(X.iloc[:, j].to_numpy(), self.n_bins, self.strategy)
            for j in range(X.shape[1])
        ]
        if self.task == "regression":
            target = discretize(target, self.n_bins, self.strategy)
        relevance = np.array([mutual_information(c, target) for c in codes])
        redundancy = np.full((X.shape[1], X.shape[1]), np.nan)
        selected, scores = [], []
        total_redundancy = np.zeros(X.shape[1])
        for _ in range(self.n_features):
            criteria = relevance.copy()
            if selected:
                last = selected[-1]
                for j in range(X.shape[1]):
                    if j not in selected:
                        value = mutual_information(codes[j], codes[last])
                        redundancy[j, last] = redundancy[last, j] = value
                        total_redundancy[j] += value
                criteria -= total_redundancy / len(selected)
            criteria[selected] = -np.inf
            chosen = int(np.argmax(criteria))
            selected.append(chosen)
            scores.append(float(criteria[chosen]))
        self.relevance_ = pd.Series(relevance, index=X.columns)
        self.redundancy_ = redundancy
        self.scores_ = np.array(scores)
        self.selection_order_ = X.columns[selected].tolist()
        self._finish(selected)
        return self
