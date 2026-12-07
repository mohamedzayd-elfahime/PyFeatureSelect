import numpy as np
import pandas as pd
import pytest

from feature_selection.utils import StandardScaler, validate_X, validate_X_y, validate_y


@pytest.mark.parametrize("bad", [np.ones((3, 2)), [[1], [2]], None])
def test_dataframe_required(bad):
    with pytest.raises(TypeError):
        validate_X(bad)


@pytest.mark.parametrize(
    "X",
    [
        pd.DataFrame(),
        pd.DataFrame([[1, 2]], columns=["a", "a"]),
        pd.DataFrame({"a": [np.nan]}),
        pd.DataFrame({"a": [np.inf]}),
        pd.DataFrame({"a": [-np.inf]}),
        pd.DataFrame({"a": [pd.NA]}, dtype="Float64"),
    ],
)
def test_invalid_matrix(X):
    with pytest.raises(ValueError):
        validate_X(X)


@pytest.mark.parametrize("values", [["a", "b"], [1 + 2j, 3j]])
def test_nonnumeric_features(values):
    with pytest.raises(TypeError):
        validate_X(pd.DataFrame({"x": values}))


@pytest.mark.parametrize(
    "y",
    [
        np.array([[1], [2]]),
        np.array([1]),
        np.array([1, np.nan]),
        np.array([1, np.inf]),
        np.array(["a", None], dtype=object),
    ],
)
def test_invalid_target(y):
    with pytest.raises(ValueError):
        validate_X_y(pd.DataFrame({"x": [1, 2]}), y)


def test_series_alignment_and_target_type():
    X = pd.DataFrame({"x": [1, 2]}, index=[4, 5])
    with pytest.raises(ValueError):
        validate_X_y(X, pd.Series([1, 2]))
    with pytest.raises(TypeError):
        validate_y([1, 2], 2)
    with pytest.raises(TypeError):
        validate_y(np.array([1j, 2j]), 2)
    assert validate_X_y(X, np.array([1, 2]))[0].shape == (2, 1)


def test_scaler_training_only_and_constant():
    X = pd.DataFrame({"x": [1.0, 3.0], "c": [2.0, 2.0]})
    scaler = StandardScaler()
    with pytest.raises(ValueError):
        scaler.transform(X)
    train = scaler.fit_transform(X)
    np.testing.assert_allclose(train.x, [-1, 1])
    np.testing.assert_allclose(train.c, 0)
    before = scaler.mean_.copy()
    test = scaler.transform(pd.DataFrame({"x": [101.0], "c": [2.0]}))
    assert test.x.iloc[0] == 99
    np.testing.assert_array_equal(scaler.mean_, before)
    with pytest.raises(ValueError):
        scaler.transform(X[["c", "x"]])
