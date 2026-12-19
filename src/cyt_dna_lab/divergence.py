"""Jensen-Shannon divergence and JSD-minimizing centroid."""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize


def _probability_vector(values: Sequence[float] | np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("probability vector must be a non-empty 1D array")
    if not np.all(np.isfinite(vector)) or np.any(vector < 0):
        raise ValueError("probabilities must be finite and non-negative")
    total = vector.sum()
    if total <= 0:
        raise ValueError("probability vector must have positive mass")
    return vector / total


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(P||Q), using natural logarithms and the 0*log(0/q)=0 convention."""
    p_vec, q_vec = _probability_vector(p), _probability_vector(q)
    if p_vec.shape != q_vec.shape:
        raise ValueError("P and Q must have the same number of categories")
    mask = p_vec > 0
    if np.any(q_vec[mask] == 0):
        return float("inf")
    return float(np.sum(p_vec[mask] * np.log(p_vec[mask] / q_vec[mask])))


def jensen_shannon_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Symmetric JSD in nats; bounded by ln(2)."""
    p_vec, q_vec = _probability_vector(p), _probability_vector(q)
    if p_vec.shape != q_vec.shape:
        raise ValueError("P and Q must have the same number of categories")
    midpoint = 0.5 * (p_vec + q_vec)
    return 0.5 * kl_divergence(p_vec, midpoint) + 0.5 * kl_divergence(q_vec, midpoint)


def jensen_shannon_distance(p: Sequence[float], q: Sequence[float]) -> float:
    """Square root of JSD, often called Jensen-Shannon distance."""
    return float(np.sqrt(jensen_shannon_divergence(p, q)))


def jensen_shannon_centroid(
    distributions: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
    tolerance: float = 1e-10,
) -> np.ndarray:
    """Find C minimizing weighted sum_k w_k * JSD(P_k, C) on the simplex."""
    if not distributions:
        raise ValueError("At least one distribution is required")
    matrix = np.vstack([_probability_vector(row) for row in distributions])
    if matrix.shape[1] < 2:
        raise ValueError("Each distribution must have at least two categories")
    if weights is None:
        weight_vec = np.full(matrix.shape[0], 1.0 / matrix.shape[0])
    else:
        weight_vec = np.asarray(weights, dtype=float)
        if weight_vec.shape != (matrix.shape[0],):
            raise ValueError("weights length must match distributions")
        if not np.all(np.isfinite(weight_vec)) or np.any(weight_vec < 0):
            raise ValueError("weights must be finite and non-negative")
        if weight_vec.sum() <= 0:
            raise ValueError("weights must have positive mass")
        weight_vec = weight_vec / weight_vec.sum()

    initial = np.average(matrix, axis=0, weights=weight_vec)
    eps = np.finfo(float).tiny

    def objective(candidate: np.ndarray) -> float:
        candidate = np.clip(candidate, eps, 1.0)
        candidate /= candidate.sum()
        return float(
            sum(
                weight * jensen_shannon_divergence(row, candidate)
                for row, weight in zip(matrix, weight_vec, strict=True)
            )
        )

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(eps, 1.0)] * matrix.shape[1],
        constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0}],
        options={"ftol": tolerance, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"JSC optimization failed: {result.message}")
    centroid = np.clip(result.x, 0.0, 1.0)
    return centroid / centroid.sum()
