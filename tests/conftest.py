import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def regression_data():
    rng = np.random.default_rng(12)
    X = pd.DataFrame(rng.normal(size=(160, 6)), columns=list("abcdef"))
    X["constant"] = 2.0
    y = 4 * X.a - 2 * X.b + 3
    return X, y


@pytest.fixture
def classification_data():
    rng = np.random.default_rng(14)
    X = pd.DataFrame(rng.normal(size=(180, 6)), columns=list("abcdef"))
    X["constant"] = 1.0
    return X, (3 * X.a - 2 * X.b > 0).astype(int)
