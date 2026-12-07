import numpy as np
import pandas as pd
import pytest

from feature_selection import (
    MRMR,
    RFECV,
    BaseSelector,
    L1LogisticSelector,
    LassoSelector,
)


@pytest.mark.parametrize(
    "factory",
    [lambda: MRMR(2), lambda: RFECV(cv=3, step=3), LassoSelector, L1LogisticSelector],
)
def test_interface(factory, classification_data):
    X, y = classification_data
    selector = factory()
    for action in [
        lambda: selector.transform(X),
        selector.get_support,
        selector.get_feature_names_out,
    ]:
        with pytest.raises(ValueError):
            action()
    selected = selector.fit_transform(X, y)
    assert isinstance(selected, pd.DataFrame)
    assert selected.index.equals(X.index)
    assert selector.n_features_in_ == X.shape[1]
    assert selector.n_features_out_ == selected.shape[1]
    assert selected.columns.tolist() == selector.get_feature_names_out()
    assert selector.get_support().dtype == bool
    mask = selector.get_support()
    mask[:] = False
    assert selector.get_support().sum() == selected.shape[1]
    names = selector.get_feature_names_out()
    names.clear()
    assert len(selector.get_feature_names_out()) == selected.shape[1]
    for bad in [X.iloc[:, :-1], X.iloc[:, ::-1], X.assign(a=np.nan)]:
        with pytest.raises(ValueError):
            selector.transform(bad)
    selected.iloc[:, :] = 999
    assert not (X == 999).any().any()
    with pytest.raises(ValueError):
        selector.fit(X, np.ones(2))
    with pytest.raises(ValueError):
        selector.transform(X)


def test_base_not_implemented(classification_data):
    with pytest.raises(NotImplementedError):
        BaseSelector().fit(*classification_data)
