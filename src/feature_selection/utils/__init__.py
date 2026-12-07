"""Validation, information estimates, splitting, and evaluation metrics."""

from .cross_validation import KFold, StratifiedKFold, train_test_split
from .metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from .mutual_information import (
    discretize,
    entropy,
    joint_entropy,
    joint_probabilities,
    marginal_probabilities,
    mutual_information,
)
from .preprocessing import StandardScaler, validate_X, validate_X_y, validate_y

__all__ = [
    "KFold",
    "StandardScaler",
    "StratifiedKFold",
    "accuracy_score",
    "discretize",
    "entropy",
    "f1_score",
    "joint_entropy",
    "joint_probabilities",
    "marginal_probabilities",
    "mean_squared_error",
    "mutual_information",
    "precision_score",
    "r2_score",
    "recall_score",
    "train_test_split",
    "validate_X",
    "validate_X_y",
    "validate_y",
]
