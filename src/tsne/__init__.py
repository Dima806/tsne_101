"""t-SNE, built from scratch in numpy.

- ``affinities``  — high-dim P: a perplexity-calibrated Gaussian.
- ``lowdim``      — low-dim Q: a Student-t kernel.
- ``objective``   — the KL divergence and its gradient (where global structure dies).
- ``optimise``    — gradient descent with momentum and early exaggeration.
"""

from __future__ import annotations

from src.tsne.affinities import (
    conditional_affinities,
    joint_affinities,
    pairwise_sq_dists,
    perplexity_of,
)
from src.tsne.lowdim import low_dim_affinities
from src.tsne.objective import kl_divergence, kl_gradient
from src.tsne.optimise import tsne, tsne_with_history

__all__ = [
    "conditional_affinities",
    "joint_affinities",
    "kl_divergence",
    "kl_gradient",
    "low_dim_affinities",
    "pairwise_sq_dists",
    "perplexity_of",
    "tsne",
    "tsne_with_history",
]
