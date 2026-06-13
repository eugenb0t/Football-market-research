from __future__ import annotations

import numpy as np

from football_market_research.odds import devig_1x2, equal_stake_roi


def test_devigged_probabilities_sum_to_one() -> None:
    probabilities = devig_1x2(np.array([[2.0, 3.5, 4.0]]))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_equal_stake_roi_uses_actual_odds() -> None:
    roi = equal_stake_roi(
        np.array(["H", "A"]),
        np.array(["H", "D"]),
        np.array([2.0, 3.0]),
    )
    assert roi == 0.0
