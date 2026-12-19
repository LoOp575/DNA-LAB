"""Jensen-Shannon divergence and CCCP Jensen-Shannon centroid."""

from collections.abc import Sequence

import numpy as np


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


def _strictly_positive(vector: np.ndarray) -> np.ndarray:
    """Keep CCCP iterates inside the open simplex required by its gradients."""
    positive = np.maximum(vector, np.finfo(float).eps)
    return positive / positive.sum()


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(P||Q), using natural logarithms and 0*log(0/q)=0."""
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


def _weighted_js_objective(matrix: np.ndarray, weights: np.ndarray, candidate: np.ndarray) -> float:
    return float(
        sum(
            weight * jensen_shannon_divergence(row, candidate)
            for row, weight in zip(matrix, weights, strict=True)
        )
    )


def jensen_shannon_centroid(
    distributions: Sequence[Sequence[float]],
    weights: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int = 10000,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float | int | bool]]:
    """Compute the JSD-minimizing centroid with the CCCP fixed-point iteration.

    The CCCP gradient is defined on the open probability simplex. Zero-valued
    input categories are therefore moved to machine epsilon and renormalized.
    With return_info=True, return (centroid, convergence metadata).
    """
    if len(distributions) == 0:
        raise ValueError("At least one distribution is required")
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")

    matrix = np.vstack([_strictly_positive(_probability_vector(row)) for row in distributions])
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

    # Natural coordinates omit the final probability, which is the reference class.
    centroid = _strictly_positive(np.average(matrix, axis=0, weights=weight_vec))
    dimension = matrix.shape[1]
    converged = False

    for iteration in range(1, max_iterations + 1):
        last = matrix[:, -1]
        current_last = centroid[-1]
        # grad F((p_i + c)/2)_j = log((p_ij+c_j)/(p_id+c_d)).
        gradient_terms = np.log(
            (matrix[:, :-1] + centroid[:-1]) /
            (last[:, None] + current_last)
        )
        mean_gradient = np.sum(weight_vec[:, None] * gradient_terms, axis=0)

        # Inverse gradient is a softmax with the final category as baseline.
        logits = np.append(mean_gradient, 0.0)
        logits -= np.max(logits)
        updated = np.exp(logits)
        updated /= updated.sum()

        delta = float(np.max(np.abs(updated - centroid)))
        centroid = updated
        if delta <= tolerance:
            converged = True
            break

    objective = _weighted_js_objective(matrix, weight_vec, centroid)
    info: dict[str, float | int | bool] = {
        "converged": converged,
        "iterations": iteration,
        "max_abs_delta": delta,
        "objective_jsd_nats": objective,
    }
    return (centroid, info) if return_info else centroid
