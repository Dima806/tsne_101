"""From-scratch t-SNE matches scikit-learn qualitatively: it separates clusters and
preserves local neighbourhoods on the same data."""

from __future__ import annotations

from sklearn.metrics import silhouette_score

from src.datasets import make_size_scenario
from src.evaluation import trustworthiness_score
from src.tsne import tsne


def _three_blobs():
    return make_size_scenario(
        specs=(("A", 40, 1.0), ("B", 40, 1.0), ("C", 40, 1.0)),
        center_scale=12.0,
    )


def test_from_scratch_separates_clusters() -> None:
    data = _three_blobs()
    Y = tsne(data.X, perplexity=20.0, n_iter=500, seed=0)
    assert silhouette_score(Y, data.labels) > 0.5


def test_from_scratch_preserves_neighbourhoods() -> None:
    data = _three_blobs()
    Y = tsne(data.X, perplexity=20.0, n_iter=500, seed=0)
    assert trustworthiness_score(data.X, Y, n_neighbors=10) > 0.85
