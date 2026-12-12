"""Plotted cluster size does NOT track true size — the tiny-tight cluster is inflated to
look as big as the huge-loose one."""

from __future__ import annotations

from src.datasets import make_size_scenario
from src.evaluation import embed_tsne, measure_size_distortion


def _size_data():
    # Equal counts, very different spreads. Index 0 = A (huge), 1 = B (tiny), 2 = C (medium).
    return make_size_scenario(
        specs=(
            ("A (huge, loose)", 80, 8.0),
            ("B (tiny, tight)", 80, 0.6),
            ("C (medium)", 80, 3.0),
        ),
        center_scale=40.0,
    )


def test_true_sizes_really_differ() -> None:
    radii = _size_data().true_radii()
    assert radii.max() / radii.min() > 5.0  # roughly 13x in practice


def test_plotted_size_does_not_track_true_size() -> None:
    data = _size_data()
    Y = embed_tsne(data.X, perplexity=30.0, seed=0)
    size = measure_size_distortion(data, Y)
    assert size.cv_true > 0.4  # true spreads vary a lot
    assert size.cv_plot < 0.2  # plotted spreads barely vary
    assert size.cv_ratio < 0.3  # the plot flattened the differences


def test_tiny_cluster_looks_as_big_as_huge() -> None:
    data = _size_data()
    Y = embed_tsne(data.X, perplexity=30.0, seed=0)
    size = measure_size_distortion(data, Y)
    true_ratio = size.true_radii[1] / size.true_radii[0]  # B / A, truly tiny
    plotted_ratio = size.plotted_radii[1] / size.plotted_radii[0]  # B / A, as plotted
    assert true_ratio < 0.25  # B is genuinely far smaller than A
    assert plotted_ratio > 0.6  # yet B is plotted nearly as big as A
