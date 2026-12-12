"""From-scratch affinities match a reference: the per-point perplexity is calibrated."""

from __future__ import annotations

import numpy as np

from src.tsne import conditional_affinities, joint_affinities, perplexity_of


def test_conditional_rows_match_target_perplexity() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 10))
    target = 15.0
    cond = conditional_affinities(X, target)
    perps = np.array([perplexity_of(cond[i]) for i in range(cond.shape[0])])
    assert np.allclose(perps, target, atol=0.5)


def test_conditional_rows_are_valid_distributions() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 8))
    cond = conditional_affinities(X, 10.0)
    assert np.allclose(cond.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.diag(cond), 0.0)
    assert cond.min() >= 0.0


def test_joint_is_symmetric_and_normalised() -> None:
    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 10))
    P = joint_affinities(X, 15.0)
    assert np.allclose(P, P.T)
    assert P.min() >= 0.0
    assert abs(float(P.sum()) - 1.0) < 1e-6
