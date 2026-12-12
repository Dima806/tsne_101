"""Low-dimensional affinities Q: a Student-t kernel with one degree of freedom.

The heavy tail is the trick that lets dissimilar points sit far apart without paying much
in the objective — and it is exactly why between-cluster distances are not preserved.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.tsne.affinities import EPS, pairwise_sq_dists


def low_dim_affinities(Y: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (Q, unnormalised weights).

    ``weights_ij = (1 + ||y_i - y_j||^2)^-1`` with a zero diagonal, and
    ``Q = weights / sum(weights)``. The raw weights are handed back because the gradient
    needs them.
    """
    weights = 1.0 / (1.0 + pairwise_sq_dists(Y))
    np.fill_diagonal(weights, 0.0)
    total = float(weights.sum())
    low = weights / max(total, EPS)
    return np.maximum(low, EPS), weights
