"""The meters: turn folklore about t-SNE plots into numbers measured against planted truth."""

from __future__ import annotations

from src.evaluation.comparison import (
    distance_preservation,
    embed_all,
    embed_pca,
    embed_tsne,
    embed_umap,
    umap_available,
)
from src.evaluation.distance_distortion import DistanceDistortion, measure_distance_distortion
from src.evaluation.neighbourhood import neighbor_overlap, trustworthiness_score
from src.evaluation.size_distortion import SizeDistortion, measure_size_distortion
from src.evaluation.stability import (
    perplexity_sweep,
    procrustes_disparity,
    seed_sweep,
    sweep_disparities,
)

__all__ = [
    "DistanceDistortion",
    "SizeDistortion",
    "distance_preservation",
    "embed_all",
    "embed_pca",
    "embed_tsne",
    "embed_umap",
    "measure_distance_distortion",
    "measure_size_distortion",
    "neighbor_overlap",
    "perplexity_sweep",
    "procrustes_disparity",
    "seed_sweep",
    "sweep_disparities",
    "trustworthiness_score",
    "umap_available",
]
