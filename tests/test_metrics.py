from __future__ import annotations

import numpy as np

from football_market_research.metrics import bootstrap_1x2_improvement, rps


def test_rps_is_zero_for_perfect_prediction() -> None:
    target = np.eye(3)
    assert rps(target, target) == 0.0


def test_bootstrap_is_reproducible() -> None:
    target = np.eye(3)
    baseline = np.full((3, 3), 1 / 3)
    first = bootstrap_1x2_improvement(
        target, baseline, target, n_iterations=100, seed=7
    )
    second = bootstrap_1x2_improvement(
        target, baseline, target, n_iterations=100, seed=7
    )
    assert first == second
    assert first["p_positive"] == 1.0
