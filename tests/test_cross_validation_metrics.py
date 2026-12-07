import numpy as np
import pandas as pd
import pytest

from feature_selection.utils import (
    KFold,
    StratifiedKFold,
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    train_test_split,
)


@pytest.mark.parametrize("kind", [KFold, StratifiedKFold])
def test_folds_partition_and_reproducibility(kind):
    X = np.zeros((22, 2))
    y = np.repeat([0, 1], [11, 11])
    first = list(kind(4, random_state=9).split(X, y))
    second = list(kind(4, random_state=9).split(X, y))
    assert sorted(np.concatenate([v for _, v in first])) == list(range(22))
    assert max(len(v) for _, v in first) - min(len(v) for _, v in first) <= 1
    for (t, v), (t2, v2) in zip(first, second):
        assert not set(t) & set(v)
        np.testing.assert_array_equal(v, v2)
        np.testing.assert_array_equal(t, t2)
        if kind is StratifiedKFold:
            assert abs(np.sum(y[v] == 0) - np.sum(y[v] == 1)) <= 1


@pytest.mark.parametrize("splits", [1, 30, True, 2.5])
def test_invalid_folds(splits):
    with pytest.raises(ValueError):
        list(KFold(splits).split(np.zeros((5, 1))))


def test_stratified_too_few():
    with pytest.raises(ValueError):
        list(StratifiedKFold(3).split(np.zeros((5, 1)), np.array([0, 0, 0, 0, 1])))
    with pytest.raises(ValueError):
        list(StratifiedKFold(2).split(np.zeros((5, 1))))


@pytest.mark.parametrize("stratify", [True, False])
def test_train_test_split(classification_data, stratify):
    X, y = classification_data
    a = train_test_split(X, y, random_state=2, stratify=stratify)
    b = train_test_split(X, y, random_state=2, stratify=stratify)
    for left, right in zip(a, b):
        pd.testing.assert_equal(left, right) if hasattr(
            pd.testing, "assert_equal"
        ) else np.testing.assert_array_equal(left, right)
    assert set(a[0].index).isdisjoint(a[1].index)
    assert len(a[0]) + len(a[1]) == len(X)
    assert a[0].index.equals(a[2].index)


@pytest.mark.parametrize("size", [0, 1, -0.1, np.nan])
def test_bad_test_size(size, classification_data):
    with pytest.raises(ValueError):
        train_test_split(*classification_data, test_size=size)


def test_metrics_exact_and_edges():
    y = np.array([1, 1, 0, 0])
    p = np.array([1, 0, 1, 0])
    for metric in (accuracy_score, precision_score, recall_score, f1_score):
        assert metric(y, p) == 0.5
    for metric in (precision_score, recall_score, f1_score):
        assert metric(np.zeros(4), np.zeros(4)) == 0
    assert mean_squared_error(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == 2.5
    assert r2_score(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == 1
    assert r2_score(np.ones(3), np.ones(3)) == 1
    assert r2_score(np.ones(3), np.zeros(3)) == 0
    assert (
        precision_score(
            np.array(["yes", "no"]), np.array(["yes", "yes"]), pos_label="yes"
        )
        == 0.5
    )


@pytest.mark.parametrize(
    "metric",
    [
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        mean_squared_error,
        r2_score,
    ],
)
def test_invalid_metric_data(metric):
    for y, p in [
        (np.array([]), np.array([])),
        (np.ones(2), np.ones(3)),
        (np.array([np.nan]), np.array([0])),
    ]:
        with pytest.raises(ValueError):
            metric(y, p)


def test_metric_class_and_sample_errors():
    with pytest.raises(ValueError):
        f1_score(np.arange(3), np.arange(3))
    with pytest.raises(ValueError):
        r2_score(np.array([1]), np.array([1]))
