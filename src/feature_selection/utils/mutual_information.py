"""Discrete empirical information estimates in nats (natural logarithms)."""

import numpy as np

from .preprocessing import validate_y


def _vector(x: np.ndarray) -> np.ndarray:
    return validate_y(np.asarray(x), len(x))


def discretize(
    x: np.ndarray, n_bins: int = 5, strategy: str = "quantile"
) -> np.ndarray:
    """Bin a finite continuous vector, collapsing repeated edges.

    Parameters
    ----------
    x : numpy.ndarray
        One-dimensional numeric observations.
    n_bins : int, default=5
        Maximum number of bins, at least two.
    strategy : {'quantile', 'uniform'}, default='quantile'
        Equal-frequency or equal-width bin edges.

    Returns
    -------
    numpy.ndarray
        Integer bin codes; constants have code zero. If the observed number
        of distinct values is at most n_bins, preserve those states exactly.

    Raises
    ------
    ValueError
        For invalid bin configuration or nonfinite input.
    """
    values = _vector(x).astype(float)
    if (
        not isinstance(n_bins, (int, np.integer))
        or isinstance(n_bins, bool)
        or n_bins < 2
    ):
        raise ValueError("n_bins must be an integer >= 2.")
    if strategy not in {"quantile", "uniform"}:
        raise ValueError("strategy must be quantile or uniform.")
    unique, inverse = np.unique(values, return_inverse=True)
    if len(unique) <= n_bins:
        return inverse
    if strategy == "quantile":
        edges = np.quantile(values, np.linspace(0, 1, n_bins + 1))
    else:
        edges = np.linspace(values.min(), values.max(), n_bins + 1)
    edges = np.unique(edges)
    return np.searchsorted(edges[1:-1], values, side="right")


def marginal_probabilities(x: np.ndarray) -> np.ndarray:
    """Estimate observed-state probabilities by relative counts.

    Parameters
    ----------
    x : numpy.ndarray
        Discrete labels.

    Returns
    -------
    numpy.ndarray
        Probabilities in sorted observed-label order.

    Raises
    ------
    ValueError
        For empty, missing or invalid input.
    """
    _, counts = np.unique(_vector(x), return_counts=True)
    return counts / counts.sum()


def joint_probabilities(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Estimate a joint table including unobserved pairs as zero.

    Parameters
    ----------
    x : numpy.ndarray
        First discrete variable.
    y : numpy.ndarray
        Second discrete variable with equal length.

    Returns
    -------
    numpy.ndarray
        Joint probability matrix in sorted label order.

    Raises
    ------
    ValueError
        For invalid vectors or incompatible lengths.
    """
    first = _vector(x)
    second = validate_y(np.asarray(y), len(first))
    _, ix = np.unique(first, return_inverse=True)
    _, iy = np.unique(second, return_inverse=True)
    counts = np.zeros((ix.max() + 1, iy.max() + 1), dtype=float)
    np.add.at(counts, (ix, iy), 1)
    return counts / len(first)


def entropy(x: np.ndarray) -> float:
    """Compute H(X) = -sum p log p from empirical discrete counts.

    Parameters
    ----------
    x : numpy.ndarray
        Discrete observations.

    Returns
    -------
    float
        Entropy in nats; zero for a constant.

    Raises
    ------
    ValueError
        If input values, dimensions or fitted state are invalid.
    """
    probabilities = marginal_probabilities(x)
    return float(-np.sum(probabilities * np.log(probabilities)))


def joint_entropy(x: np.ndarray, y: np.ndarray) -> float:
    """Compute H(X,Y), omitting zero-probability cells.

    Parameters
    ----------
    x : numpy.ndarray
        First discrete variable.
    y : numpy.ndarray
        Second discrete variable.

    Returns
    -------
    float
        Joint entropy in nats.

    Raises
    ------
    ValueError
        If input values, dimensions or fitted state are invalid.
    """
    probabilities = joint_probabilities(x, y)
    positive = probabilities[probabilities > 0]
    return float(-np.sum(positive * np.log(positive)))


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Compute I(X;Y) = sum p(x,y) log[p(x,y)/(p(x)p(y))].

    Parameters
    ----------
    x : numpy.ndarray
        First discrete variable.
    y : numpy.ndarray
        Second discrete variable.

    Returns
    -------
    float
        Nonnegative empirical mutual information in nats.

    Raises
    ------
    ValueError
        If input values, dimensions or fitted state are invalid.
    """
    joint = joint_probabilities(x, y)
    independent = joint.sum(axis=1)[:, None] * joint.sum(axis=0)[None, :]
    mask = joint > 0
    return max(
        0.0, float(np.sum(joint[mask] * np.log(joint[mask] / independent[mask])))
    )
