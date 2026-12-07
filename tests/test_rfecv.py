from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from feature_selection import RFECV
from feature_selection.models import LinearRegression, LogisticRegression
from feature_selection.utils import KFold


class RecordingEstimator(LinearRegression):
    calls: ClassVar[list] = []

    def fit(self, X, y):
        type(self).calls.append((tuple(X.index), tuple(X.columns), X.mean().to_numpy()))
        return super().fit(X, y)


def test_rfecv_fold_isolation_and_training_only_scaling(regression_data):
    X, y = regression_data
    # Large offsets would expose scaling fitted outside the training fold.
    X = X.copy()
    X.loc[X.index[:30], "a"] += 100
    y = 4 * X.a - 2 * X.b + 3
    RecordingEstimator.calls = []
    selector = RFECV(RecordingEstimator(), cv=3, step=2, random_state=8).fit(X, y)
    counts = selector.cv_results_["n_features"]
    assert counts.tolist() == [1, 3, 5, 7]
    calls_per_fold = len(counts)
    folds = list(KFold(3, random_state=8).split(X, y))
    for fold, (train, validation) in enumerate(folds):
        calls = RecordingEstimator.calls[
            fold * calls_per_fold : (fold + 1) * calls_per_fold
        ]
        assert len(calls) == calls_per_fold
        for rows, columns, mean in calls:
            assert rows == tuple(X.iloc[train].index)
            assert not set(rows) & set(X.iloc[validation].index)
            np.testing.assert_allclose(mean, 0, atol=1e-12)
        assert len(calls[0][1]) == X.shape[1]
    # Full-data fitting starts only after every fold's entire RFE path.
    assert len(RecordingEstimator.calls[3 * calls_per_fold][0]) == len(X)
    assert selector.n_features_ == selector.get_support().sum()
    np.testing.assert_array_equal(selector.ranking_ == 1, selector.get_support())
    assert np.isfinite(selector.cv_results_["mean_test_score"]).all()


def test_rfecv_tie_uses_smallest_and_refits():
    X = pd.DataFrame({"signal": np.arange(20.0), "constant": np.ones(20)})
    selector = RFECV(LinearRegression(), cv=4, random_state=2).fit(X, np.arange(20.0))
    assert selector.n_features_ == 1
    assert selector.get_feature_names_out() == ["signal"]
    np.testing.assert_allclose(
        selector.estimator_.predict(selector.scaler_.transform(selector.transform(X))),
        np.arange(20.0),
        atol=1e-10,
    )


def test_rfecv_classification_reproducible(classification_data):
    X, y = classification_data
    a = RFECV(cv=3, step=2, scoring="accuracy", random_state=2).fit(X, y)
    b = RFECV(
        LogisticRegression(), cv=3, step=2, scoring="accuracy", random_state=2
    ).fit(X, y)
    assert a.get_feature_names_out() == b.get_feature_names_out()
    np.testing.assert_array_equal(
        a.cv_results_["mean_test_score"], b.cv_results_["mean_test_score"]
    )
    assert {"a", "b"} <= set(a.get_feature_names_out())


@pytest.mark.parametrize(
    "scoring", ["neg_mean_squared_error", lambda y, p: -float(np.mean((y - p) ** 2))]
)
def test_rfecv_regression_scoring(scoring, regression_data):
    model = RFECV(LinearRegression(), cv=3, step=3, scoring=scoring).fit(
        *regression_data
    )
    assert model.n_features_ >= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"step": 0},
        {"step": 1.5},
        {"min_features_to_select": 0},
        {"min_features_to_select": 99},
        {"scoring": "unknown"},
        {"cv": 1},
    ],
)
def test_rfecv_invalid(kwargs, classification_data):
    with pytest.raises(ValueError):
        RFECV(**kwargs).fit(*classification_data)


def test_rfecv_overlap_rejected(regression_data):
    class BadSplitter:
        def split(self, X, y):
            return [(np.arange(10), np.arange(5)), (np.arange(10), np.arange(5))]

    with pytest.raises(ValueError, match="overlap"):
        RFECV(LinearRegression(), cv=BadSplitter()).fit(*regression_data)


def test_estimator_coefficients_validated_even_without_elimination(regression_data):
    class MissingCoefficients:
        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

        def score(self, X, y):
            return 0.0

    X, y = regression_data
    with pytest.raises(ValueError, match="coef_"):
        RFECV(MissingCoefficients(), cv=3, min_features_to_select=X.shape[1]).fit(X, y)
