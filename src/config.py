"""Typed settings loaded from ``config/settings.yaml`` (pydantic-settings + pyyaml).

All tunable knobs — cluster sizes, separations, perplexities, seeds — live in the YAML
file so tests, notebooks and the app share one source of planted truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


class TSNEParams(BaseModel):
    """Defaults for the from-scratch optimiser."""

    perplexity: float = 30.0
    n_components: int = 2
    n_iter: int = 1000
    learning_rate: float = 200.0
    early_exaggeration: float = 12.0
    exaggeration_iters: int = 250
    momentum_initial: float = 0.5
    momentum_final: float = 0.8
    momentum_switch_iter: int = 250
    init: str = "pca"


class ClusterSpec(BaseModel):
    """One planted cluster: a known point count and a known spread."""

    label: str
    n: int
    std: float


class SizeScenario(BaseModel):
    n_dims: int = 10
    center_scale: float = 40.0
    clusters: list[ClusterSpec] = Field(default_factory=list)


class DistanceScenario(BaseModel):
    n_dims: int = 10
    center_scale: float = 20.0
    n_clusters: int = 6
    std: float = 1.2
    n_per_cluster: int = 100


class NoClusterScenario(BaseModel):
    n_dims: int = 10
    n: int = 600
    std: float = 1.0


class Scenarios(BaseModel):
    size: SizeScenario = Field(default_factory=SizeScenario)
    distance: DistanceScenario = Field(default_factory=DistanceScenario)
    no_cluster: NoClusterScenario = Field(default_factory=NoClusterScenario)


class Settings(BaseSettings):
    """Top-level settings; override any field with a ``TSNE101_`` env var if needed."""

    model_config = SettingsConfigDict(env_prefix="TSNE101_", extra="ignore")

    seed: int = 42
    n_dims: int = 10
    tsne: TSNEParams = Field(default_factory=TSNEParams)
    perplexity_sweep: list[float] = Field(default_factory=lambda: [5.0, 15.0, 30.0, 50.0, 100.0])
    seed_sweep: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    trustworthiness_k: int = 10
    scenarios: Scenarios = Field(default_factory=Scenarios)


def load_settings(path: str | Path | None = None) -> Settings:
    """Load settings from YAML, falling back to field defaults if the file is absent."""
    target = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    data: dict[str, Any] = {}
    if target.exists():
        loaded = yaml.safe_load(target.read_text())
        if isinstance(loaded, dict):
            data = loaded
    return Settings(**data)
