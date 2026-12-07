"""Internal optimization helpers shared by sparse and dense models."""

import warnings

import numpy as np


def _numeric_target(y: np.ndarray) -> np.ndarray:
    try:
        result = y.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError("Regression requires a numeric target.") from error
    if not np.isfinite(result).all():
        raise ValueError("Regression requires finite numeric targets.")
    return result


def _positive_int(value: int, name: str) -> None:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _nonnegative(value: float, name: str, positive: bool = False) -> None:
    if (
        not np.isscalar(value)
        or not np.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}."
        )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    result = np.empty_like(z, dtype=float)
    mask = z >= 0
    result[mask] = 1 / (1 + np.exp(-z[mask]))
    exponential = np.exp(z[~mask])
    result[~mask] = exponential / (1 + exponential)
    return result


def _soft(x: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


def _logistic_solve(
    X: np.ndarray, y: np.ndarray, alpha: float, l2: float, max_iter: int, tol: float
) -> tuple:
    design = np.column_stack([X, np.ones(len(X))])
    lipschitz = np.linalg.norm(design, 2) ** 2 / (4 * len(X)) + l2
    step = 1 / max(lipschitz, np.finfo(float).eps)
    weights = np.zeros(design.shape[1])
    extrapolated = weights.copy()
    acceleration = 1.0
    history = []
    converged = False
    for iteration in range(1, max_iter + 1):
        gradient = design.T @ (_sigmoid(design @ extrapolated) - y) / len(X)
        gradient[:-1] += l2 * extrapolated[:-1]
        updated = extrapolated - step * gradient
        updated[:-1] = _soft(updated[:-1], step * alpha)
        logits = design @ updated
        objective = (
            np.mean(np.logaddexp(0, logits) - y * logits)
            + alpha * np.abs(updated[:-1]).sum()
            + 0.5 * l2 * (updated[:-1] @ updated[:-1])
        )
        history.append(float(objective))
        # Check the proximal gradient mapping at the actual iterate.
        grad = design.T @ (_sigmoid(logits) - y) / len(X)
        grad[:-1] += l2 * updated[:-1]
        proximal = updated - step * grad
        proximal[:-1] = _soft(proximal[:-1], step * alpha)
        optimality = np.max(np.abs(updated - proximal)) / step
        if optimality <= tol:
            weights = updated
            converged = True
            break
        next_acceleration = (1 + np.sqrt(1 + 4 * acceleration**2)) / 2
        extrapolated = updated + (acceleration - 1) / next_acceleration * (
            updated - weights
        )
        weights = updated
        acceleration = next_acceleration
    if not converged:
        warnings.warn(
            "Logistic optimization reached max_iter before convergence.",
            RuntimeWarning,
            stacklevel=3,
        )
    return (
        weights[:-1],
        float(weights[-1]),
        iteration,
        converged,
        history,
        float(optimality),
    )
