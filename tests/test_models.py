import numpy as np
import pandas as pd
import pytest

from feature_selection.models import LinearRegression, LogisticRegression


def test_linear_exact_and_rank_deficiency(regression_data):
    X, y = regression_data
    X["duplicate"] = X.a
    model = LinearRegression().fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-12)
    assert model.score(X, y) == pytest.approx(1)
    assert model.rank_ < X.shape[1]
    assert model.intercept_ == pytest.approx(3)
    assert model.converged_


def test_linear_without_intercept():
    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    model = LinearRegression(fit_intercept=False).fit(X, np.array([0.0, 2.0, 4.0]))
    assert model.intercept_ == 0
    np.testing.assert_allclose(model.coef_, [2])


def test_logistic_strings_probabilities_and_optimality(classification_data):
    X, y = classification_data
    labels = np.where(y == 1, "yes", "no")
    model = LogisticRegression(tol=1e-7).fit(X, labels)
    probability = model.predict_proba(X)
    assert probability.shape == (len(X), 2)
    np.testing.assert_allclose(probability.sum(axis=1), 1)
    assert np.all((probability >= 0) & (probability <= 1))
    assert model.score(X, labels) > 0.95
    assert model.converged_ and model.optimality_ <= model.tol
    assert model.coef_[-1] == 0
    shifted = X.copy()
    shifted.a *= 100
    shifted.a += 20
    other = LogisticRegression(tol=1e-7).fit(shifted, labels)
    np.testing.assert_allclose(probability, other.predict_proba(shifted), atol=1e-8)


def test_logistic_extreme_values():
    X = pd.DataFrame({"x": [-1e100, -1e99, 1e99, 1e100]})
    model = LogisticRegression().fit(X, np.array([0, 0, 1, 1]))
    assert np.isfinite(model.predict_proba(X)).all()


@pytest.mark.parametrize("model", [LinearRegression(), LogisticRegression()])
def test_models_unfitted(model):
    with pytest.raises(ValueError):
        model.predict(pd.DataFrame({"x": [0.0]}))


@pytest.mark.parametrize("y", [np.zeros(4), np.arange(4)])
def test_logistic_rejects_class_count(y):
    with pytest.raises(ValueError):
        LogisticRegression().fit(pd.DataFrame({"x": np.arange(4)}), y)


@pytest.mark.parametrize(
    "kwargs", [{"l2": -1}, {"max_iter": 0}, {"tol": 0}, {"tol": np.nan}]
)
def test_logistic_invalid(kwargs, classification_data):
    with pytest.raises(ValueError):
        LogisticRegression(**kwargs).fit(*classification_data)


def test_logistic_reports_nonconvergence(classification_data):
    with pytest.warns(RuntimeWarning):
        model = LogisticRegression(max_iter=1, tol=1e-14).fit(*classification_data)
    assert not model.converged_


def test_logistic_intercept_only_matches_empirical_probability():
    X = pd.DataFrame({"constant": np.ones(20)})
    y = np.array([0] * 5 + [1] * 15)
    model = LogisticRegression(tol=1e-9).fit(X, y)
    assert model.intercept_ == pytest.approx(np.log(3), abs=1e-7)
    assert model.coef_[0] == 0
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], 0.75, atol=1e-8)
