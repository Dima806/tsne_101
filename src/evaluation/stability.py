"""Stability meter: how much the embedding rearranges across perplexity and seed.

There is no single t-SNE plot, only a family of them. Procrustes disparity (after optimal
scale/rotation/reflection alignment, in [0, 1]) measures how different two embeddings are;
near 0 means the same picture, near 1 means a different one.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import procrustes

from src.evaluation.comparison import embed_tsne

EmbedFn = Callable[[NDArray[np.float64], float, int], NDArray[np.float64]]


def _default_embed(X: NDArray[np.float64], perplexity: float, seed: int) -> NDArray[np.float64]:
    return embed_tsne(X, perplexity=perplexity, seed=seed)


def perplexity_sweep(
    X: NDArray[np.float64],
    perplexities: list[float],
    seed: int = 0,
    embed_fn: EmbedFn = _default_embed,
) -> list[NDArray[np.float64]]:
    """One embedding per perplexity, seed held fixed."""
    return [embed_fn(X, p, seed) for p in perplexities]


def seed_sweep(
    X: NDArray[np.float64],
    seeds: list[int],
    perplexity: float = 30.0,
    embed_fn: EmbedFn = _default_embed,
) -> list[NDArray[np.float64]]:
    """One embedding per random seed, perplexity held fixed."""
    return [embed_fn(X, perplexity, s) for s in seeds]


def procrustes_disparity(Y1: NDArray[np.float64], Y2: NDArray[np.float64]) -> float:
    """Shape difference between two embeddings after optimal alignment, in [0, 1]."""
    _, _, disparity = procrustes(Y1, Y2)
    return float(disparity)


def sweep_disparities(embeddings: list[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Procrustes disparity of each embedding against the first (the reference setting)."""
    if not embeddings:
        return np.zeros(0, dtype=np.float64)
    reference = embeddings[0]
    return np.array([procrustes_disparity(reference, Y) for Y in embeddings], dtype=np.float64)
