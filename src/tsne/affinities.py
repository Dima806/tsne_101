"""High-dimensional affinities P: a Gaussian kernel calibrated to a target perplexity.

For each point i we choose the bandwidth beta_i = 1 / (2 sigma_i^2) by binary search so
that the perplexity of its conditional distribution matches the requested value. This is
the only place the *local* neighbourhood is defined — and it is all t-SNE ever tries to
preserve.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

EPS = 1e-12


def pairwise_sq_dists(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Squared Euclidean distances, shape (n, n), diagonal forced to 0."""
    sq = np.sum(X * X, axis=1)
    dist = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    np.fill_diagonal(dist, 0.0)
    return np.maximum(dist, 0.0)


def _row_from_beta(dist_sq: NDArray[np.float64], beta: float) -> tuple[NDArray[np.float64], float]:
    """Return (normalised affinity row, Shannon entropy in nats) for one bandwidth."""
    affinity = np.exp(-dist_sq * beta)
    total = float(affinity.sum())
    if total < EPS:
        total = EPS
    entropy = float(np.log(total) + beta * np.sum(dist_sq * affinity) / total)
    return affinity / total, entropy


def conditional_affinities(
    X: NDArray[np.float64],
    perplexity: float,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> NDArray[np.float64]:
    """Row-stochastic conditional probabilities p_{j|i} with per-row perplexity calibration."""
    dist = pairwise_sq_dists(X)
    n = X.shape[0]
    cond = np.zeros((n, n), dtype=np.float64)
    log_target = np.log(perplexity)
    for i in range(n):
        others = np.delete(np.arange(n), i)
        dist_i = dist[i, others]
        beta = 1.0
        beta_min, beta_max = -np.inf, np.inf
        row, entropy = _row_from_beta(dist_i, beta)
        for _ in range(max_iter):
            diff = entropy - log_target
            if abs(diff) < tol:
                break
            if diff > 0.0:  # entropy (and perplexity) too high -> sharpen -> raise beta
                beta_min = beta
                beta = beta * 2.0 if beta_max == np.inf else (beta + beta_max) / 2.0
            else:
                beta_max = beta
                beta = beta / 2.0 if beta_min == -np.inf else (beta + beta_min) / 2.0
            row, entropy = _row_from_beta(dist_i, beta)
        cond[i, others] = row
    return cond


def joint_affinities(
    X: NDArray[np.float64],
    perplexity: float,
    tol: float = 1e-5,
    max_iter: int = 50,
) -> NDArray[np.float64]:
    """Symmetric joint probabilities p_{ij} = (p_{j|i} + p_{i|j}) / 2N, floored at EPS."""
    cond = conditional_affinities(X, perplexity, tol=tol, max_iter=max_iter)
    n = X.shape[0]
    joint = (cond + cond.T) / (2.0 * n)
    return np.maximum(joint, EPS)


def perplexity_of(prob_row: NDArray[np.float64]) -> float:
    """Effective perplexity 2^H of a probability row (H in bits)."""
    probs = prob_row[prob_row > 0.0]
    entropy_bits = -np.sum(probs * np.log2(probs))
    return float(2.0**entropy_bits)
