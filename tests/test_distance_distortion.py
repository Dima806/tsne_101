"""Plotted between-cluster distance does NOT track true separation; PCA keeps it, t-SNE
does not."""

from __future__ import annotations

from src.datasets import make_distance_scenario
from src.evaluation import (
    distance_preservation,
    embed_pca,
    embed_tsne,
    measure_distance_distortion,
)


def _distance_data():
    return make_distance_scenario(n_per_cluster=50, seed=42)


def test_plotted_distance_does_not_track_true_distance() -> None:
    data = _distance_data()
    # Classic (random-init) t-SNE is where global distances truly scramble.
    Y = embed_tsne(data.X, perplexity=30.0, seed=0, init="random")
    dist = measure_distance_distortion(data, Y)
    assert dist.cv_true > 0.1  # the planted separations genuinely differ
    assert dist.pearson < 0.6  # but the plot does not reflect them


def test_pca_preserves_distance_better_than_tsne() -> None:
    data = _distance_data()
    tsne_embedding = embed_tsne(data.X, perplexity=30.0, seed=0, init="random")
    pca_embedding = embed_pca(data.X)
    assert distance_preservation(data.X, pca_embedding) > distance_preservation(
        data.X, tsne_embedding
    )
