"""Synthetic data with planted truth — the only way to check the plot against reality."""

from __future__ import annotations

from src.datasets.synthetic import (
    PlantedData,
    make_distance_scenario,
    make_no_cluster,
    make_size_scenario,
    make_swiss_roll,
)

__all__ = [
    "PlantedData",
    "make_distance_scenario",
    "make_no_cluster",
    "make_size_scenario",
    "make_swiss_roll",
]
