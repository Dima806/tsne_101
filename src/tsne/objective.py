"""The KL-divergence objective and its gradient — the heart of the argument.

C = KL(P || Q) = sum_ij p_ij log(p_ij / q_ij).

Because p_ij is essentially zero for far-apart points, far pairs contribute almost nothing
to C. The optimiser therefore spends all of its effort matching *local* affinities and is
free to place well-separated clusters anywhere. Global structure is not lost by accident;
it is simply not in the objective.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def kl_divergence(P: NDArray[np.float64], Q: NDArray[np.float64]) -> float:
    """KL(P || Q) for the joint affinity matrices."""
    return float(np.sum(P * np.log(P / Q)))


def kl_gradient(
    P: NDArray[np.float64],
    Q: NDArray[np.float64],
    Y: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Gradient dC/dY, shape (n, n_components).

    dC/dy_i = 4 * sum_j (p_ij - q_ij) (1 + ||y_i - y_j||^2)^-1 (y_i - y_j),
    where ``weights_ij = (1 + ||y_i - y_j||^2)^-1`` come from :func:`low_dim_affinities`.
    """
    forces = (P - Q) * weights
    return 4.0 * (forces.sum(axis=1)[:, None] * Y - forces @ Y)
