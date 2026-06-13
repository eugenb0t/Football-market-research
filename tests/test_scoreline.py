from __future__ import annotations

import numpy as np

from football_market_research.cross_market import build_joint_grid, joint_query
from football_market_research.scoreline import (
    project_1x2,
    project_ah,
    project_ou,
    scoreline_matrix,
    synthetic_sanity,
)


def test_scoreline_synthetic_recovery() -> None:
    assert all(row["passed"] for row in synthetic_sanity())


def test_quarter_handicap_is_split_between_half_lines() -> None:
    matrix = np.zeros((11, 11))
    matrix[1, 1] = 1.0
    assert project_ah(matrix, -0.25) == (0.0, 1.0)
    assert project_ah(matrix, 0.25) == (1.0, 0.0)


def test_joint_query_returns_normalized_1x2() -> None:
    grid = build_joint_grid(totals=20, shares=24, rhos=5)
    matrix = scoreline_matrix(1.5, 1.0, 0.04)
    result = joint_query(
        grid,
        np.asarray([project_1x2(matrix)]),
        np.asarray([project_ou(matrix)[0]]),
        np.asarray([np.nan]),
        np.asarray([np.nan]),
        weight_ou=1.0,
        weight_ah=0.0,
    )
    np.testing.assert_allclose(result["p_1x2"].sum(axis=1), 1.0)
