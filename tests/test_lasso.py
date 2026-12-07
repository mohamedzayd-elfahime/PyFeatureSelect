import numpy as np
import pandas as pd
import pytest

from feature_selection import L1LogisticSelector, LassoSelector
from feature_selection.embedded import soft_threshold


def test_soft_threshold():
    np.testing.assert_allclose(
        soft_threshold(np.array([-3.0, -0.5, 0, 0.5, 3]), 1), [-2, 0, 0, 0, 2]
    )
    assert soft_threshold(3.0, 1) == 2
    with pytest.raises(ValueError):
        soft_threshold(2.0, -1)


def test_lasso_orthogonal_closed_form():
    X = pd.DataFrame(
        {"a": [-1.0, -1.0, 1.0, 1.0], "b": [-1.0, 1.0, -1.0, 1.0], "c": 2.0}
    )
    y = 3 * X.a + 0.1 * X.b + 4
    model = LassoSelector(alpha=0.5, tol=1e-10).fit(X, y)
    np.testing.assert_allclose(model.coef_, [2.5, 0, 0], atol=1e-12)
    assert model.intercept_ == pytest.approx(4)
    assert model.get_feature_names_out() == ["a"]
    assert model.converged_ and model.optimality_ <= model.tol
    assert np.all(np.diff(model.objective_history_) <= 1e-12)


def test_lasso_sparse_signal_and_correlated(regression_data):
    X, y = regression_data
    X["duplicate"] = X.a
    model = LassoSelector(alpha=0.1).fit(X, y)
    assert model.converged_
    assert "b" in model.get_feature_names_out()
    assert set(model.get_feature_names_out()) <= {"a", "b", "duplicate"}
    assert np.all(np.diff(model.objective_history_) <= 1e-10)


def test_lasso_zero_penalty_and_empty_support(regression_data):
    X, y = regression_data
    model = LassoSelector(alpha=0, tol=1e-9).fit(X, y)
    np.testing.assert_allclose(
        X.to_numpy() @ model.coef_ + model.intercept_, y, atol=1e-7
    )
    empty = LassoSelector(alpha=1e6).fit(X, y)
    assert empty.transform(X).shape == (len(X), 0)
    assert not empty.get_support().any()


@pytest.mark.parametrize("kind", [LassoSelector, L1LogisticSelector])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": -1},
        {"max_iter": 0},
        {"tol": 0},
        {"selection_tol": -1},
        {"alpha": np.inf},
    ],
)
def test_sparse_invalid(kind, kwargs, classification_data):
    with pytest.raises(ValueError):
        kind(**kwargs).fit(*classification_data)


def test_lasso_nonconvergence(regression_data):
    with pytest.warns(RuntimeWarning):
        model = LassoSelector(max_iter=1, tol=1e-14).fit(*regression_data)
    assert not model.converged_


def test_l1_logistic_optimality_and_sparse(classification_data):
    X, y = classification_data
    model = L1LogisticSelector(alpha=0.05, tol=1e-7).fit(X, y)
    assert model.converged_ and model.optimality_ <= model.tol
    assert set(model.get_feature_names_out()) == {"a", "b"}
    assert model.coef_[-1] == 0
    assert model.objective_history_[-1] < model.objective_history_[0]
    with pytest.raises(ValueError):
        L1LogisticSelector().fit(X, np.zeros(len(X)))


def test_lasso_scaling_invariance_and_constant_target(regression_data):
    X, y = regression_data
    changed = X.copy()
    changed.a = 1000 * changed.a + 42
    first = LassoSelector(alpha=0.1).fit(X, y)
    second = LassoSelector(alpha=0.1).fit(changed, y)
    assert first.get_feature_names_out() == second.get_feature_names_out()
    np.testing.assert_allclose(
        first.coef_standardized_, second.coef_standardized_, atol=1e-10
    )
    constant = LassoSelector().fit(X, np.full(len(X), 7.0))
    assert constant.get_feature_names_out() == []
    assert constant.intercept_ == 7
    assert constant.converged_
