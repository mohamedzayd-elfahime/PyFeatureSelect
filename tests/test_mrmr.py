import numpy as np
import pandas as pd
import pytest

from feature_selection import MRMR


def test_mrmr_relevance_redundancy_order():
    a = np.tile([0, 0, 1, 1], 8)
    b = np.tile([0, 1, 0, 1], 8)
    X = pd.DataFrame({"a": a, "duplicate": a, "b": b, "constant": 1})
    selector = MRMR(3, n_bins=2).fit(X, a)
    assert selector.selection_order_[0] == "a"
    assert selector.relevance_["a"] == pytest.approx(np.log(2))
    assert selector.scores_[1] == pytest.approx(0)
    assert selector.relevance_["constant"] == 0
    assert selector.transform(X).columns.tolist() == selector.selection_order_
    np.testing.assert_array_equal(
        selector.get_support(), X.columns.isin(selector.selection_order_)
    )
    assert selector.n_features_out_ == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_features": 0},
        {"n_features": 99},
        {"n_features": 1.5},
        {"n_features": True},
        {"task": "invalid"},
        {"n_bins": 1},
    ],
)
def test_mrmr_invalid(kwargs, classification_data):
    X, y = classification_data
    with pytest.raises(ValueError):
        MRMR(**({"n_features": 2} | kwargs)).fit(X, y)


def test_regression_target_discretization(regression_data):
    X, y = regression_data
    a = MRMR(2, task="regression").fit(X, y)
    b = MRMR(2, task="regression").fit(X, y)
    assert a.get_feature_names_out() == b.get_feature_names_out()
    assert "a" in a.get_feature_names_out()


def test_binary_features_default_binning():
    X = pd.DataFrame({"signal": [0, 0, 1, 1], "constant": [1] * 4})
    selector = MRMR(n_features=1).fit(X, np.array([0, 0, 1, 1]))
    assert selector.get_feature_names_out() == ["signal"]
    assert selector.relevance_["signal"] == pytest.approx(np.log(2))


def test_all_constant_features_have_deterministic_selection():
    X = pd.DataFrame(np.ones((10, 3)), columns=["a", "b", "c"])
    selector = MRMR(2).fit(X, np.array(["no", "yes"] * 5))
    assert selector.get_feature_names_out() == ["a", "b"]
    np.testing.assert_allclose(selector.scores_, 0)
