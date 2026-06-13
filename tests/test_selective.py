from __future__ import annotations

import numpy as np
import pandas as pd

from football_market_research.selective import (
    conditional_edge,
    weekly_group_separation,
)


def test_conditional_edge_enforces_minimum_sample() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=20, freq="D"),
            "result": ["H", "D", "A", "H", "D"] * 4,
        }
    )
    probabilities = np.full((20, 3), 1 / 3)
    result = conditional_edge(
        frame,
        np.ones(20, dtype=bool),
        probabilities,
        probabilities,
        min_matches=30,
    )
    assert result == {"status": "too_few", "n_selected": 20}


def test_weekly_group_separation_detects_higher_group() -> None:
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=120, freq="D"),
            "value": np.r_[np.zeros(60), np.ones(60)],
            "high": np.r_[np.zeros(60, dtype=bool), np.ones(60, dtype=bool)],
        }
    )
    result = weekly_group_separation(
        frame,
        "value",
        "high",
        n_iterations=200,
        seed=7,
    )
    assert result["point_estimate"] == 1.0
    assert result["p_positive"] == 1.0
