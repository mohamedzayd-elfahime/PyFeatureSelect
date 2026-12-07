"""Fold-local recursive feature elimination and candidate-count validation."""

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd

from ..base import BaseSelector
from ..models.logistic_regression import LogisticRegression
from ..utils._numerics import _positive_int
from ..utils.cross_validation import KFold, StratifiedKFold
from ..utils.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from ..utils.preprocessing import StandardScaler


class RFECV(BaseSelector):
    """Select a feature count by cross-validating fold-specific RFE paths.

    Parameters
    ----------
    estimator : object or None, default=None
        Deep-copyable estimator implementing fit, predict, score and coef_.
        Defaults to the package binary LogisticRegression.
    cv : int or splitter, default=5
        Fold count or object exposing split(X, y). Integer folds are stratified
        when the estimator has predict_proba; otherwise ordinary K-fold.
    scoring : str, callable or None, default=None
        accuracy, precision, recall, f1, r2, neg_mean_squared_error, or a
        callable(y_true, y_pred). Larger is always better. None uses score.
    step : int, default=1
        Features removed per round; the minimum count is always evaluated.
    min_features_to_select : int, default=1
        Smallest candidate subset.
    random_state : int or None, default=None
        Seed used for generated cross-validation folds.

    Returns
    -------
    RFECV
        Unfitted selector. Ties in mean score favor fewer features.

    Examples
    --------
    >>> from feature_selection.models import LinearRegression
    >>> X = pd.DataFrame({'x': [0., 1., 2., 3.], 'c': [1.]*4})
    >>> RFECV(LinearRegression(), cv=2).fit(X, np.arange(4.)).n_features_
    1
    """

    def __init__(
        self,
        estimator: Any = None,
        cv: Any = 5,
        scoring: str | Callable | None = None,
        step: int = 1,
        min_features_to_select: int = 1,
        random_state: int | None = None,
    ) -> None:
        super().__init__()
        self.estimator, self.cv, self.scoring = estimator, cv, scoring
        self.step, self.min_features_to_select = step, min_features_to_select
        self.random_state = random_state

    def _score(self, model: Any, X: pd.DataFrame, y: np.ndarray) -> float:
        if self.scoring is None:
            result = model.score(X, y)
        else:
            prediction = model.predict(X)
            if callable(self.scoring):
                result = self.scoring(y, prediction)
            else:
                metrics = {
                    "accuracy": accuracy_score,
                    "precision": precision_score,
                    "recall": recall_score,
                    "f1": f1_score,
                    "r2": r2_score,
                    "neg_mean_squared_error": lambda a, b: -mean_squared_error(a, b),
                }
                if self.scoring not in metrics:
                    raise ValueError("Unsupported scoring function.")
                result = metrics[self.scoring](y, prediction)
        if not np.isscalar(result) or not np.isfinite(result):
            raise ValueError("Scoring must return a finite scalar.")
        return float(result)

    def _path(self, template: Any, X: pd.DataFrame, y: np.ndarray, minimum: int) -> Any:
        active = np.arange(X.shape[1])
        ranking = np.ones(X.shape[1], dtype=int)
        while True:
            data = X.iloc[:, active]
            scaler = StandardScaler().fit(data)
            model = deepcopy(template).fit(scaler.transform(data), y)
            if not hasattr(model, "coef_"):
                raise ValueError("Fitted estimator must expose coef_.")
            importance = np.abs(np.asarray(model.coef_, dtype=float))
            if (
                importance.ndim != 1
                or len(importance) != len(active)
                or not np.isfinite(importance).all()
            ):
                raise ValueError(
                    "Estimator coef_ must be a finite feature-length vector."
                )
            yield active.copy(), model, scaler, ranking.copy()
            if len(active) == minimum:
                break
            remove = min(self.step, len(active) - minimum)
            weakest = np.argsort(importance, kind="stable")[:remove]
            active = np.delete(active, weakest)
            ranking[~np.isin(np.arange(X.shape[1]), active)] += 1

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RFECV":
        """Evaluate RFE within each fold, then refit RFE on all training rows.

        Parameters
        ----------
        X : pandas.DataFrame
            Training matrix only; test rows must never enter this method.
        y : pandas.Series or numpy.ndarray
            Aligned supervised target.

        Returns
        -------
        RFECV
            Self with ranking_, support_, n_features_, cv_results_, estimator_,
            scaler_, and fold_support_. cv_results_ contains ascending feature
            counts, mean/std validation scores, and each split score.

        Raises
        ------
        ValueError
            For invalid parameters, splits, scores, coefficients or data.
        TypeError
            If the estimator or cv does not provide the required interface.
        """
        target = self._initialize(X, y)
        _positive_int(self.step, "step")
        _positive_int(self.min_features_to_select, "min_features_to_select")
        if self.min_features_to_select > X.shape[1]:
            raise ValueError("Minimum count exceeds available columns.")
        template = (
            self.estimator if self.estimator is not None else LogisticRegression()
        )
        if not all(hasattr(template, attr) for attr in ("fit", "predict", "score")):
            raise TypeError("Estimator must provide fit, predict and score.")
        if isinstance(self.cv, (int, np.integer)) and not isinstance(self.cv, bool):
            splitter = (
                StratifiedKFold if hasattr(template, "predict_proba") else KFold
            )(self.cv, shuffle=True, random_state=self.random_state)
        elif hasattr(self.cv, "split"):
            splitter = self.cv
        else:
            raise TypeError("cv must be an integer or splitter.")
        scores: dict[int, list[float]] = {}
        self.fold_support_ = {}
        folds = list(splitter.split(X, target))
        if len(folds) < 2:
            raise ValueError("Cross-validation requires at least two folds.")
        validation_indices = []
        for train, validation in folds:
            train, validation = np.asarray(train), np.asarray(validation)
            for indices in (train, validation):
                if (
                    indices.ndim != 1
                    or len(indices) == 0
                    or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0)
                    or np.any(indices >= len(X))
                    or len(np.unique(indices)) != len(indices)
                ):
                    raise ValueError(
                        "Fold indices must be unique valid integer positions."
                    )
            if np.intersect1d(train, validation).size:
                raise ValueError("Training and validation indices must not overlap.")
            validation_indices.extend(validation)
            for active, model, scaler, _ in self._path(
                template, X.iloc[train], target[train], self.min_features_to_select
            ):
                evaluation = scaler.transform(X.iloc[validation, active])
                scores.setdefault(len(active), []).append(
                    self._score(model, evaluation, target[validation])
                )
                self.fold_support_.setdefault(len(active), []).append(
                    X.columns[active].tolist()
                )
        if sorted(validation_indices) != list(range(len(X))):
            raise ValueError(
                "Validation folds must partition all observations exactly once."
            )
        counts = np.array(sorted(scores))
        values = np.array([scores[count] for count in counts])
        self.cv_results_ = {
            "n_features": counts,
            "mean_test_score": values.mean(axis=1),
            "std_test_score": values.std(axis=1),
        }
        for fold in range(len(folds)):
            self.cv_results_[f"split{fold}_test_score"] = values[:, fold].copy()
        best_count = int(counts[np.argmax(self.cv_results_["mean_test_score"])])
        for active, model, scaler, ranking in self._path(
            template, X, target, best_count
        ):
            pass
        self.estimator_, self.scaler_, self.ranking_ = model, scaler, ranking
        self.n_features_ = best_count
        self._finish(active)
        return self
