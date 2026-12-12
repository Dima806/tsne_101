"""Side-by-side harness: embed the same data with t-SNE, PCA and (optionally) UMAP.

PCA keeps global structure and distances; t-SNE and UMAP share a local focus and the same
size/distance cautions. ``distance_preservation`` makes that contrast a single number.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.tsne.affinities import pairwise_sq_dists


def embed_tsne(
    X: NDArray[np.float64],
    perplexity: float = 30.0,
    seed: int = 0,
    max_iter: int = 1000,
    init: str = "pca",
) -> NDArray[np.float64]:
    """Reference scikit-learn t-SNE (used where scale or speed matters).

    ``init="pca"`` keeps some global structure (the modern default); ``init="random"`` is
    classic t-SNE and the setting under which between-cluster distances truly scramble.
    """
    model = TSNE(
        n_components=2,
        perplexity=perplexity,
        init=init,
        learning_rate="auto",
        max_iter=max_iter,
        random_state=seed,
    )
    return model.fit_transform(X).astype(np.float64)


def embed_pca(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """PCA to 2-D — the global-structure baseline."""
    return PCA(n_components=2, random_state=0).fit_transform(X).astype(np.float64)


def umap_available() -> bool:
    """True if the optional ``umap-learn`` extra is installed."""
    try:
        import umap  # noqa: F401
    except ImportError:
        return False
    return True


def embed_umap(
    X: NDArray[np.float64],
    n_neighbors: int = 15,
    seed: int = 0,
) -> NDArray[np.float64]:
    """UMAP to 2-D (requires the optional ``umap`` extra)."""
    import umap

    model = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=seed)
    return model.fit_transform(X).astype(np.float64)


def embed_all(
    X: NDArray[np.float64],
    perplexity: float = 30.0,
    seed: int = 0,
) -> dict[str, NDArray[np.float64]]:
    """All available methods keyed by name; UMAP included only if installed."""
    out: dict[str, NDArray[np.float64]] = {
        "PCA": embed_pca(X),
        "t-SNE": embed_tsne(X, perplexity=perplexity, seed=seed),
    }
    if umap_available():
        out["UMAP"] = embed_umap(X, seed=seed)
    return out


def distance_preservation(X: NDArray[np.float64], Y: NDArray[np.float64]) -> float:
    """Pearson correlation between high-dim and low-dim pairwise distances (global fidelity)."""
    rows, cols = np.triu_indices(X.shape[0], k=1)
    high = np.sqrt(pairwise_sq_dists(X))[rows, cols]
    low = np.sqrt(pairwise_sq_dists(Y))[rows, cols]
    return float(pearsonr(high, low).statistic)
