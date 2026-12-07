"""Metrics with explicit empty-input and zero-denominator behavior."""

from collections.abc import Hashable

import numpy as np

from ._numerics import _numeric_target
from .preprocessing import validate_y


def _pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true = validate_y(y_true, len(y_true))
    predicted = validate_y(y_pred, len(true))
    return true, predicted


def _binary_counts(
    y_true: np.ndarray, y_pred: np.ndarray, pos_label: Hashable
) -> tuple[int, int, int]:
    true, predicted = _pair(y_true, y_pred)
    labels = set(true.tolist()) | set(predicted.tolist())
    if len(labels) > 2 or (len(labels) == 2 and pos_label not in labels):
        raise ValueError(
            "Binary metrics require at most two labels including pos_label."
        )
    positive, guessed = true == pos_label, predicted == pos_label
    return (
        int(np.sum(positive & guessed)),
        int(np.sum(~positive & guessed)),
        int(np.sum(positive & ~guessed)),
    )


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the fraction of identical labels.

    Parameters
    ----------
    y_true : numpy.ndarray or pandas.Series
        Nonempty true labels.
    y_pred : numpy.ndarray or pandas.Series
        Same-length predictions.

    Returns
    -------
    float
        Accuracy in [0, 1].

    Raises
    ------
    ValueError
        For empty, nonfinite, missing or mismatched vectors.
    """
    true, predicted = _pair(y_true, y_pred)
    return float(np.mean(true == predicted))


def precision_score(
    y_true: np.ndarray, y_pred: np.ndarray, pos_label: Hashable = 1
) -> float:
    """Compute TP/(TP+FP), returning zero if no positives are predicted.

    Parameters
    ----------
    y_true : numpy.ndarray or pandas.Series
        Binary true labels.
    y_pred : numpy.ndarray or pandas.Series
        Binary predictions.
    pos_label : hashable, default=1
        Positive class label.

    Returns
    -------
    float
        Binary precision; undefined ratios are zero.

    Raises
    ------
    ValueError
        For invalid vectors or more than two labels.
    """
    tp, fp, _ = _binary_counts(y_true, y_pred, pos_label)
    return tp / (tp + fp) if tp + fp else 0.0


def recall_score(
    y_true: np.ndarray, y_pred: np.ndarray, pos_label: Hashable = 1
) -> float:
    """Compute TP/(TP+FN), returning zero if no true positives exist.

    Parameters
    ----------
    y_true : numpy.ndarray or pandas.Series
        Binary true labels.
    y_pred : numpy.ndarray or pandas.Series
        Binary predictions.
    pos_label : hashable, default=1
        Positive class label.

    Returns
    -------
    float
        Binary recall; undefined ratios are zero.

    Raises
    ------
    ValueError
        For invalid vectors or more than two labels.
    """
    tp, _, fn = _binary_counts(y_true, y_pred, pos_label)
    return tp / (tp + fn) if tp + fn else 0.0


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: Hashable = 1) -> float:
    """Compute 2TP/(2TP+FP+FN), defining the zero denominator as zero.

    Parameters
    ----------
    y_true : numpy.ndarray or pandas.Series
        Binary true labels.
    y_pred : numpy.ndarray or pandas.Series
        Binary predictions.
    pos_label : hashable, default=1
        Positive class label.

    Returns
    -------
    float
        Binary F1 score.

    Raises
    ------
    ValueError
        For invalid vectors or more than two labels.
    """
    tp, fp, fn = _binary_counts(y_true, y_pred, pos_label)
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 0.0


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute mean squared prediction residual.

    Parameters
    ----------
    y_true : numpy.ndarray or pandas.Series
        Finite numeric observations.
    y_pred : numpy.ndarray or pandas.Series
        Finite numeric predictions.

    Returns
    -------
    float
        Nonnegative squared error.

    Raises
    ------
    ValueError
        For invalid vectors or nonnumeric targets.
    """
    true, predicted = _pair(y_true, y_pred)
    return float(np.mean((_numeric_target(true) - _numeric_target(predicted)) ** 2))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute 1-SSE/SST, with finite constant-target convention.

    Parameters
    ----------
    y_true : numpy.ndarray or pandas.Series
        Finite numeric observations; at least two.
    y_pred : numpy.ndarray or pandas.Series
        Numeric predictions of matching length.

    Returns
    -------
    float
        R squared. Constant true targets return 1 for exact predictions,
        otherwise 0. Negative scores are allowed.

    Raises
    ------
    ValueError
        For invalid vectors or fewer than two observations.
    """
    true, predicted = _pair(y_true, y_pred)
    true, predicted = _numeric_target(true), _numeric_target(predicted)
    if len(true) < 2:
        raise ValueError("R squared requires at least two observations.")
    residual = float(np.sum((true - predicted) ** 2))
    total = float(np.sum((true - true.mean()) ** 2))
    return 1 - residual / total if total else float(residual == 0)
