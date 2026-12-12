"""Distance meter: plotted between-cluster distance vs TRUE separation.

We plant clusters at wildly unequal distances, then correlate the planted pairwise centroid
distances with the ones measured in the plot. t-SNE does not preserve them, so the
correlation is weak and the plotted gaps are far more uniform than the true ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr, spearmanr

from src.datasets.synthetic import PlantedData


@dataclass
class DistanceDistortion:
    true_distances: NDArray[np.float64]  # condensed upper triangle
    plotted_distances: NDArray[np.float64]
    pearson: float  # linear agreement of true vs plotted distances; ~1 would mean "preserved"
    spearman: float  # rank agreement
    cv_true: float
    cv_plot: float


def _cv(values: NDArray[np.float64]) -> float:
    mean = float(np.mean(values))
    if abs(mean) < 1e-12:
        return 0.0
    return float(np.std(values) / mean)


def _condensed(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]


def plotted_center_distances(
    Y: NDArray[np.float64], labels: NDArray[np.int_], n_clusters: int
) -> NDArray[np.float64]:
    """Full matrix of distances between embedded cluster centroids."""
    centroids = np.array([Y[labels == k].mean(axis=0) for k in range(n_clusters)])
    diff = centroids[:, None, :] - centroids[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def measure_distance_distortion(
    planted: PlantedData, Y: NDArray[np.float64]
) -> DistanceDistortion:
    true_d = _condensed(planted.true_center_distances())
    plot_d = _condensed(plotted_center_distances(Y, planted.labels, planted.n_clusters))
    return DistanceDistortion(
        true_distances=true_d,
        plotted_distances=plot_d,
        pearson=float(pearsonr(true_d, plot_d).statistic),
        spearman=float(spearmanr(true_d, plot_d).statistic),
        cv_true=_cv(true_d),
        cv_plot=_cv(plot_d),
    )
