"""Gradient descent with momentum and early exaggeration — the from-scratch optimiser."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.tsne.affinities import EPS, joint_affinities
from src.tsne.lowdim import low_dim_affinities
from src.tsne.objective import kl_divergence, kl_gradient


def _pca_init(X: NDArray[np.float64], n_components: int) -> NDArray[np.float64]:
    """Deterministic PCA initialisation, scaled to a small std (as sklearn does)."""
    centered = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    embedded = centered @ vt[:n_components].T
    scale = float(embedded[:, 0].std()) + EPS
    return embedded / scale * 1e-4


def _optimise(
    X: NDArray[np.float64],
    *,
    perplexity: float,
    n_components: int,
    n_iter: int,
    learning_rate: float,
    early_exaggeration: float,
    exaggeration_iters: int,
    momentum_initial: float,
    momentum_final: float,
    momentum_switch_iter: int,
    init: str,
    seed: int,
) -> tuple[NDArray[np.float64], list[float]]:
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]

    p_true = joint_affinities(X, perplexity)
    P = p_true * early_exaggeration

    if init == "pca":
        Y = _pca_init(X, n_components)
    else:
        Y = rng.normal(0.0, 1e-4, size=(n, n_components))

    update = np.zeros_like(Y)
    kl_curve: list[float] = []

    for step in range(n_iter):
        Q, weights = low_dim_affinities(Y)
        grad = kl_gradient(P, Q, Y, weights)
        momentum = momentum_initial if step < momentum_switch_iter else momentum_final
        update = momentum * update - learning_rate * grad
        Y = Y + update
        Y = Y - Y.mean(axis=0)
        if step + 1 == exaggeration_iters:
            P = p_true
        if step % 50 == 0 or step == n_iter - 1:
            kl_curve.append(kl_divergence(p_true, Q))

    return Y, kl_curve


def tsne(
    X: NDArray[np.float64],
    *,
    perplexity: float = 30.0,
    n_components: int = 2,
    n_iter: int = 1000,
    learning_rate: float = 200.0,
    early_exaggeration: float = 12.0,
    exaggeration_iters: int = 250,
    momentum_initial: float = 0.5,
    momentum_final: float = 0.8,
    momentum_switch_iter: int = 250,
    init: str = "pca",
    seed: int = 0,
) -> NDArray[np.float64]:
    """Embed ``X`` (n, d) into ``n_components`` dimensions with from-scratch t-SNE."""
    embedding, _ = _optimise(
        X,
        perplexity=perplexity,
        n_components=n_components,
        n_iter=n_iter,
        learning_rate=learning_rate,
        early_exaggeration=early_exaggeration,
        exaggeration_iters=exaggeration_iters,
        momentum_initial=momentum_initial,
        momentum_final=momentum_final,
        momentum_switch_iter=momentum_switch_iter,
        init=init,
        seed=seed,
    )
    return embedding


def tsne_with_history(
    X: NDArray[np.float64],
    *,
    perplexity: float = 30.0,
    n_components: int = 2,
    n_iter: int = 1000,
    learning_rate: float = 200.0,
    early_exaggeration: float = 12.0,
    exaggeration_iters: int = 250,
    momentum_initial: float = 0.5,
    momentum_final: float = 0.8,
    momentum_switch_iter: int = 250,
    init: str = "pca",
    seed: int = 0,
) -> tuple[NDArray[np.float64], list[float]]:
    """Like :func:`tsne` but also return the KL-divergence curve (sampled every 50 steps)."""
    return _optimise(
        X,
        perplexity=perplexity,
        n_components=n_components,
        n_iter=n_iter,
        learning_rate=learning_rate,
        early_exaggeration=early_exaggeration,
        exaggeration_iters=exaggeration_iters,
        momentum_initial=momentum_initial,
        momentum_final=momentum_final,
        momentum_switch_iter=momentum_switch_iter,
        init=init,
        seed=seed,
    )
