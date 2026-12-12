"""Size meter: plotted cluster area vs TRUE cluster spread.

t-SNE equalises densities, so the dramatic spread differences we plant are flattened in the
plot. We quantify that with the coefficient of variation (CV = std / mean) across clusters:
a large true CV collapses to a small plotted CV, and the plotted ranking need not match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from src.datasets.synthetic import PlantedData


@dataclass
class SizeDistortion:
    names: list[str]
    true_radii: NDArray[np.float64]
    plotted_radii: NDArray[np.float64]
    cv_true: float
    cv_plot: float
    cv_ratio: float  # cv_plot / cv_true; << 1 means size differences were flattened
    spearman: float  # rank correlation of true vs plotted size


def _cv(values: NDArray[np.float64]) -> float:
    mean = float(np.mean(values))
    if abs(mean) < 1e-12:
        return 0.0
    return float(np.std(values) / mean)


def plotted_radii(
    Y: NDArray[np.float64], labels: NDArray[np.int_], n_clusters: int
) -> NDArray[np.float64]:
    """Mean distance from each cluster's embedded points to its embedded centroid."""
    radii = np.empty(n_clusters, dtype=np.float64)
    for k in range(n_clusters):
        points = Y[labels == k]
        centroid = points.mean(axis=0)
        radii[k] = float(np.mean(np.linalg.norm(points - centroid, axis=1)))
    return radii


def measure_size_distortion(planted: PlantedData, Y: NDArray[np.float64]) -> SizeDistortion:
    true_radii = planted.true_radii()
    plot_radii = plotted_radii(Y, planted.labels, planted.n_clusters)
    cv_true = _cv(true_radii)
    cv_plot = _cv(plot_radii)
    rho = spearmanr(true_radii, plot_radii).statistic if planted.n_clusters > 2 else float("nan")
    return SizeDistortion(
        names=planted.names,
        true_radii=true_radii,
        plotted_radii=plot_radii,
        cv_true=cv_true,
        cv_plot=cv_plot,
        cv_ratio=cv_plot / cv_true if cv_true > 1e-12 else 0.0,
        spearman=float(rho),
    )
