"""Local neighbourhoods ARE preserved — the honest, useful core of t-SNE."""

from __future__ import annotations

from src.datasets import make_size_scenario, make_swiss_roll
from src.evaluation import embed_tsne, trustworthiness_score


def test_neighbourhoods_preserved_on_clusters() -> None:
    data = make_size_scenario(
        specs=(("A", 80, 8.0), ("B", 80, 0.6), ("C", 80, 3.0)),
        center_scale=40.0,
    )
    Y = embed_tsne(data.X, perplexity=30.0, seed=0)
    assert trustworthiness_score(data.X, Y, n_neighbors=10) > 0.9


def test_neighbourhoods_preserved_on_manifold() -> None:
    X, _ = make_swiss_roll(n=400, seed=0)
    Y = embed_tsne(X, perplexity=30.0, seed=0)
    assert trustworthiness_score(X, Y, n_neighbors=10) > 0.95
