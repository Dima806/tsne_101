"""Planted-truth generators: clusters with KNOWN sizes and separations, plus controls.

Because we place every point, we know the true spread of each cluster and the true distance
between every pair of clusters. That is what the distortion meters compare the plot against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_swiss_roll as _sk_swiss_roll

# (label, n_points, std) — the canonical SIZE showpiece. EQUAL point counts but very
# different true spreads, so t-SNE's density equalisation makes the tiny-tight cluster
# inflate to the same plotted size as the huge-loose one: plotted area carries no size info.
SIZE_SPECS: tuple[tuple[str, int, float], ...] = (
    ("A (huge, loose)", 150, 8.0),
    ("B (tiny, tight)", 150, 0.6),
    ("C (medium)", 150, 3.0),
)


@dataclass
class PlantedData:
    """A dataset whose structure we placed on purpose."""

    X: NDArray[np.float64]
    labels: NDArray[np.int_]
    centers: NDArray[np.float64]  # (n_clusters, n_dims) — the planted centres
    names: list[str]

    @property
    def n_clusters(self) -> int:
        return self.centers.shape[0]

    @property
    def cluster_sizes(self) -> NDArray[np.int_]:
        return np.array([int(np.sum(self.labels == k)) for k in range(self.n_clusters)])

    def true_radii(self) -> NDArray[np.float64]:
        """Mean distance from each cluster's points to its planted centre (true spread)."""
        radii = np.empty(self.n_clusters, dtype=np.float64)
        for k in range(self.n_clusters):
            points = self.X[self.labels == k]
            radii[k] = float(np.mean(np.linalg.norm(points - self.centers[k], axis=1)))
        return radii

    def true_center_distances(self) -> NDArray[np.float64]:
        """Full (n_clusters, n_clusters) matrix of distances between planted centres."""
        diff = self.centers[:, None, :] - self.centers[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=2))


def _assemble(
    centers: NDArray[np.float64],
    stds: list[float],
    counts: list[int],
    names: list[str],
    seed: int,
) -> PlantedData:
    rng = np.random.default_rng(seed)
    n_dims = centers.shape[1]
    blocks: list[NDArray[np.float64]] = []
    labels: list[NDArray[np.int_]] = []
    for k, (center, std, count) in enumerate(zip(centers, stds, counts, strict=True)):
        points = rng.normal(0.0, 1.0, size=(count, n_dims)) * std + center
        blocks.append(points)
        labels.append(np.full(count, k, dtype=np.int_))
    X = np.vstack(blocks)
    y = np.concatenate(labels)
    order = rng.permutation(X.shape[0])
    return PlantedData(X=X[order], labels=y[order], centers=centers, names=names)


def make_size_scenario(
    n_dims: int = 10,
    center_scale: float = 40.0,
    specs: tuple[tuple[str, int, float], ...] = SIZE_SPECS,
    seed: int = 42,
) -> PlantedData:
    """Clusters with very different true spreads, placed on distinct axes so they stay apart."""
    n_clusters = len(specs)
    centers = np.zeros((n_clusters, n_dims), dtype=np.float64)
    for k in range(n_clusters):
        centers[k, k % n_dims] = center_scale
    names = [spec[0] for spec in specs]
    counts = [spec[1] for spec in specs]
    stds = [spec[2] for spec in specs]
    return _assemble(centers, stds, counts, names, seed)


def make_distance_scenario(
    n_dims: int = 10,
    center_scale: float = 20.0,
    n_clusters: int = 6,
    std: float = 1.2,
    n_per_cluster: int = 100,
    seed: int = 42,
) -> PlantedData:
    """Tight clusters at deliberately UNEQUAL known separations (random centres)."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, center_scale, size=(n_clusters, n_dims))
    names = [f"C{k}" for k in range(n_clusters)]
    stds = [std] * n_clusters
    counts = [n_per_cluster] * n_clusters
    return _assemble(centers, stds, counts, names, seed + 1)


def make_no_cluster(
    n_dims: int = 10,
    n: int = 600,
    std: float = 1.0,
    seed: int = 42,
) -> PlantedData:
    """The control: ONE smooth Gaussian blob (no clusters at all)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, std, size=(n, n_dims))
    return PlantedData(
        X=X,
        labels=np.zeros(n, dtype=np.int_),
        centers=np.zeros((1, n_dims), dtype=np.float64),
        names=["single smooth blob"],
    )


def make_swiss_roll(
    n: int = 800,
    noise: float = 0.05,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """A known 2-D manifold embedded in 3-D; ``color`` is position along the roll."""
    X, color = _sk_swiss_roll(n_samples=n, noise=noise, random_state=seed)
    return X.astype(np.float64), color.astype(np.float64)
