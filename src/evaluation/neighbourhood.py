"""Neighbourhood preservation — the one thing t-SNE actually keeps.

Trustworthiness answers: of each point's near neighbours in the plot, how many were truly
near in the original space? High trustworthiness is the honest, useful core of t-SNE.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors


def trustworthiness_score(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    n_neighbors: int = 10,
) -> float:
    """sklearn trustworthiness in [0, 1]; 1 means every plotted neighbour was a true one."""
    return float(trustworthiness(X, Y, n_neighbors=n_neighbors))


def _knn_indices(data: NDArray[np.float64], k: int) -> NDArray[np.int_]:
    model = NearestNeighbors(n_neighbors=k + 1).fit(data)
    neighbors = model.kneighbors(return_distance=False)
    return neighbors[:, 1:]  # drop self


def neighbor_overlap(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    k: int = 10,
) -> float:
    """Mean fraction of each point's k nearest neighbours shared between ``X`` and ``Y``."""
    a = _knn_indices(X, k)
    b = _knn_indices(Y, k)
    overlaps = np.array(
        [len(set(a[i].tolist()) & set(b[i].tolist())) / k for i in range(a.shape[0])]
    )
    return float(overlaps.mean())
