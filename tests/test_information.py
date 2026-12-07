import numpy as np
import pytest

from feature_selection.utils import (
    discretize,
    entropy,
    joint_entropy,
    joint_probabilities,
    marginal_probabilities,
    mutual_information,
)


def test_information_exact():
    x = np.array([0, 0, 1, 1])
    z = np.array([0, 1, 0, 1])
    np.testing.assert_allclose(marginal_probabilities(x), [0.5, 0.5])
    np.testing.assert_allclose(joint_probabilities(x, z), np.full((2, 2), 0.25))
    assert entropy(x) == pytest.approx(np.log(2))
    assert joint_entropy(x, z) == pytest.approx(np.log(4))
    assert mutual_information(x, x) == pytest.approx(np.log(2))
    assert mutual_information(x, z) == pytest.approx(0)
    assert mutual_information(x, np.ones(4)) == 0
    assert mutual_information(x, z) == mutual_information(z, x)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_discretization(strategy):
    codes = discretize(np.arange(8.0), n_bins=4, strategy=strategy)
    np.testing.assert_array_equal(codes, np.repeat(np.arange(4), 2))
    np.testing.assert_array_equal(discretize(np.ones(5), 4, strategy), 0)
    assert len(np.unique(discretize(np.array([0.0, 0.0, 0.0, 1.0]), 6, strategy))) <= 6


@pytest.mark.parametrize(
    "bins,strategy", [(1, "uniform"), (2.5, "quantile"), (True, "uniform"), (3, "bad")]
)
def test_invalid_discretization(bins, strategy):
    with pytest.raises(ValueError):
        discretize(np.arange(4), bins, strategy)


@pytest.mark.parametrize(
    "x,y",
    [
        (np.array([]), np.array([])),
        (np.arange(2), np.arange(3)),
        (np.array([np.nan]), np.array([0])),
    ],
)
def test_invalid_information(x, y):
    with pytest.raises(ValueError):
        mutual_information(x, y)


def test_low_cardinality_is_preserved_with_default_bins():
    values = np.array([0.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(discretize(values), values)
    assert entropy(discretize(values)) > 0
