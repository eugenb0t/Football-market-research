"""Efficient cross-market scoreline fitting on a deterministic 3D grid."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import poisson

MAX_GOALS = 10


def build_joint_grid(
    *,
    totals: int = 72,
    shares: int = 88,
    rhos: int = 9,
) -> dict:
    total_values = np.geomspace(0.35, 6.0, totals)
    share_values = np.linspace(0.08, 0.92, shares)
    rho_values = np.linspace(-0.16, 0.16, rhos)
    total, share, rho = np.meshgrid(
        total_values, share_values, rho_values, indexing="ij"
    )
    lambda_h = (total * share).ravel()
    lambda_a = (total * (1.0 - share)).ravel()
    rho_flat = rho.ravel()
    goals = np.arange(MAX_GOALS + 1)
    matrices = np.empty(
        (len(lambda_h), MAX_GOALS + 1, MAX_GOALS + 1),
        dtype=np.float32,
    )
    p_1x2 = np.empty((len(lambda_h), 3), dtype=np.float32)
    p_over = np.empty(len(lambda_h), dtype=np.float32)
    home_index, away_index = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))
    for index, (home_rate, away_rate, dc_rho) in enumerate(
        zip(lambda_h, lambda_a, rho_flat, strict=True)
    ):
        matrix = np.outer(
            poisson.pmf(goals, home_rate),
            poisson.pmf(goals, away_rate),
        )
        tau = np.ones_like(matrix)
        tau[0, 0] = 1.0 - home_rate * away_rate * dc_rho
        tau[0, 1] = 1.0 + home_rate * dc_rho
        tau[1, 0] = 1.0 + away_rate * dc_rho
        tau[1, 1] = 1.0 - dc_rho
        matrix = np.clip(matrix * tau, 1e-12, None)
        matrix /= matrix.sum()
        matrices[index] = matrix
        p_1x2[index] = (
            matrix[home_index > away_index].sum(),
            matrix[home_index == away_index].sum(),
            matrix[home_index < away_index].sum(),
        )
        p_over[index] = matrix[(home_index + away_index) > 2.5].sum()
    return {
        "lambda_h": lambda_h,
        "lambda_a": lambda_a,
        "rho": rho_flat,
        "matrices": matrices,
        "p_1x2": p_1x2,
        "p_over": p_over,
    }


def grid_ah_projection(grid: dict, handicap: float) -> np.ndarray:
    home, away = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))
    quarter = round(float(handicap) * 4.0) / 4.0
    if abs(quarter * 2.0 - round(quarter * 2.0)) > 1e-9:
        lines = (
            np.floor(quarter * 2.0) / 2.0,
            np.ceil(quarter * 2.0) / 2.0,
        )
    else:
        lines = (quarter,)
    home_win = np.zeros_like(home, dtype=float)
    away_win = np.zeros_like(home, dtype=float)
    for line in lines:
        margin = home - away + line
        weight = 1.0 / len(lines)
        home_win += weight * (margin > 0)
        away_win += weight * (margin < 0)
    matrices = grid["matrices"]
    p_home = (matrices * home_win).sum(axis=(1, 2))
    p_away = (matrices * away_win).sum(axis=(1, 2))
    denominator = p_home + p_away
    return np.divide(
        p_home,
        denominator,
        out=np.full_like(p_home, 0.5),
        where=denominator > 0,
    )


def joint_query(
    grid: dict,
    targets_1x2: np.ndarray,
    targets_over: np.ndarray,
    targets_ah: np.ndarray,
    handicaps: np.ndarray,
    *,
    weight_ou: float,
    weight_ah: float,
) -> dict:
    """Fit rows by nearest weighted market projections."""
    targets_1x2 = np.asarray(targets_1x2, dtype=float)
    targets_over = np.asarray(targets_over, dtype=float)
    targets_ah = np.asarray(targets_ah, dtype=float)
    handicaps = np.asarray(handicaps, dtype=float)
    result_index = np.empty(len(targets_1x2), dtype=int)
    distance = np.empty(len(targets_1x2), dtype=float)
    rounded_lines = np.round(handicaps * 4.0) / 4.0
    missing_ah = ~np.isfinite(targets_ah) | ~np.isfinite(rounded_lines)

    groups = [np.flatnonzero(missing_ah)]
    groups.extend(
        np.flatnonzero(rounded_lines == line)
        for line in np.unique(rounded_lines[~missing_ah])
    )
    for indices in groups:
        if len(indices) == 0:
            continue
        use_ah = weight_ah > 0 and not missing_ah[indices[0]]
        coordinates = [grid["p_1x2"]]
        targets = [targets_1x2[indices]]
        if weight_ou > 0:
            coordinates.append(np.sqrt(weight_ou) * grid["p_over"][:, None])
            targets.append(np.sqrt(weight_ou) * targets_over[indices, None])
        if use_ah:
            ah_projection = grid_ah_projection(grid, rounded_lines[indices[0]])
            coordinates.append(np.sqrt(weight_ah) * ah_projection[:, None])
            targets.append(np.sqrt(weight_ah) * targets_ah[indices, None])
        tree = cKDTree(np.column_stack(coordinates))
        group_distance, group_index = tree.query(np.column_stack(targets), workers=-1)
        result_index[indices] = group_index
        distance[indices] = group_distance
    return {
        "index": result_index,
        "distance": distance,
        "lambda_h": grid["lambda_h"][result_index],
        "lambda_a": grid["lambda_a"][result_index],
        "rho": grid["rho"][result_index],
        "p_1x2": grid["p_1x2"][result_index].astype(float),
        "p_over": grid["p_over"][result_index].astype(float),
    }
