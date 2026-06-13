"""Recover scoreline distributions from de-vigged market projections."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import poisson

MAX_GOALS = 10


def scoreline_matrix(
    lambda_h: float,
    lambda_a: float,
    rho: float = 0.0,
) -> np.ndarray:
    goals = np.arange(MAX_GOALS + 1)
    matrix = np.outer(
        poisson.pmf(goals, lambda_h),
        poisson.pmf(goals, lambda_a),
    )
    tau = np.ones_like(matrix)
    tau[0, 0] = 1.0 - lambda_h * lambda_a * rho
    tau[0, 1] = 1.0 + lambda_h * rho
    tau[1, 0] = 1.0 + lambda_a * rho
    tau[1, 1] = 1.0 - rho
    matrix = np.clip(matrix * tau, 1e-12, None)
    return matrix / matrix.sum()


def project_1x2(matrix: np.ndarray) -> tuple[float, float, float]:
    home, away = np.indices(matrix.shape)
    return (
        float(matrix[home > away].sum()),
        float(matrix[home == away].sum()),
        float(matrix[home < away].sum()),
    )


def project_ou(
    matrix: np.ndarray,
    line: float = 2.5,
) -> tuple[float, float]:
    home, away = np.indices(matrix.shape)
    over = float(matrix[(home + away) > line].sum())
    return over, 1.0 - over


def project_ah(
    matrix: np.ndarray,
    handicap: float,
) -> tuple[float, float]:
    home, away = np.indices(matrix.shape)
    quarter = round(float(handicap) * 4.0) / 4.0
    if abs(quarter * 2.0 - round(quarter * 2.0)) > 1e-9:
        lower = np.floor(quarter * 2.0) / 2.0
        upper = np.ceil(quarter * 2.0) / 2.0
        lines = (lower, upper)
    else:
        lines = (quarter,)
    home_win = np.zeros_like(matrix, dtype=float)
    away_win = np.zeros_like(matrix, dtype=float)
    for line in lines:
        adjusted = home - away + line
        weight = 1.0 / len(lines)
        home_win += weight * (adjusted > 0)
        away_win += weight * (adjusted < 0)
    p_home = float((matrix * home_win).sum())
    p_away = float((matrix * away_win).sum())
    denominator = p_home + p_away
    if denominator <= 0:
        return 0.5, 0.5
    return p_home / denominator, p_away / denominator


def fit_scoreline(
    targets: dict,
    x0: tuple[float, float, float] = (1.3, 1.1, 0.05),
    fixed_rho: float | None = None,
) -> dict:
    """Fit all identifiable parameters; fix rho for 1X2-only inversion."""

    def unpack(params: np.ndarray) -> tuple[float, float, float]:
        lambda_h = float(np.exp(params[0]))
        lambda_a = float(np.exp(params[1]))
        rho = (
            float(fixed_rho)
            if fixed_rho is not None
            else float(np.tanh(params[2]) * 0.2)
        )
        return lambda_h, lambda_a, rho

    def objective(params: np.ndarray) -> float:
        lambda_h, lambda_a, rho = unpack(params)
        matrix = scoreline_matrix(lambda_h, lambda_a, rho)
        loss = 0.0
        if "1x2" in targets:
            projected = project_1x2(matrix)
            loss += sum(
                (projected[index] - targets["1x2"][index]) ** 2 for index in range(3)
            )
        if "ou25" in targets:
            projected = project_ou(matrix)
            loss += sum(
                (projected[index] - targets["ou25"][index]) ** 2 for index in range(2)
            )
        if "ah" in targets:
            line, target_home, target_away = targets["ah"]
            projected = project_ah(matrix, line)
            loss += (projected[0] - target_home) ** 2
            loss += (projected[1] - target_away) ** 2
        return float(loss)

    initial = [np.log(x0[0]), np.log(x0[1])]
    if fixed_rho is None:
        initial.append(np.arctanh(np.clip(x0[2] / 0.2, -0.99, 0.99)))
    result = minimize(
        objective,
        np.asarray(initial, dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 1200, "xatol": 1e-7, "fatol": 1e-12},
    )
    lambda_h, lambda_a, rho = unpack(result.x)
    return {
        "lambda_h": lambda_h,
        "lambda_a": lambda_a,
        "rho": rho,
        "loss": float(result.fun),
        "converged": bool(result.success),
        "iterations": int(result.nit),
    }


def synthetic_sanity() -> list[dict]:
    cases = [
        (1.20, 0.85, -0.06),
        (1.65, 1.10, 0.03),
        (2.10, 0.70, 0.08),
        (0.95, 1.45, -0.02),
    ]
    rows = []
    for lambda_h, lambda_a, rho in cases:
        matrix = scoreline_matrix(lambda_h, lambda_a, rho)
        fitted = fit_scoreline(
            {
                "1x2": project_1x2(matrix),
                "ou25": project_ou(matrix),
            },
            x0=(1.3, 1.1, 0.01),
        )
        recovered = scoreline_matrix(
            fitted["lambda_h"],
            fitted["lambda_a"],
            fitted["rho"],
        )
        projection_error = max(
            *np.abs(
                np.asarray(project_1x2(recovered)) - np.asarray(project_1x2(matrix))
            ),
            *np.abs(np.asarray(project_ou(recovered)) - np.asarray(project_ou(matrix))),
        )
        rows.append(
            {
                "true_lambda_h": lambda_h,
                "true_lambda_a": lambda_a,
                "true_rho": rho,
                **fitted,
                "max_lambda_error": float(
                    max(
                        abs(fitted["lambda_h"] - lambda_h),
                        abs(fitted["lambda_a"] - lambda_a),
                    )
                ),
                "rho_error": float(abs(fitted["rho"] - rho)),
                "max_projection_error": float(projection_error),
                "passed": bool(
                    max(
                        abs(fitted["lambda_h"] - lambda_h),
                        abs(fitted["lambda_a"] - lambda_a),
                    )
                    < 0.01
                    and projection_error < 0.001
                ),
            }
        )
    return rows


def build_fixed_rho_grid(
    rho: float,
    *,
    lambda_min: float = 0.20,
    lambda_max: float = 4.50,
    points: int = 480,
) -> dict:
    """Precompute a dense deterministic grid for bulk 1X2 inversion."""
    values = np.geomspace(lambda_min, lambda_max, points)
    lambda_h, lambda_a = np.meshgrid(values, values, indexing="ij")
    flat_h = lambda_h.ravel()
    flat_a = lambda_a.ravel()
    projections = np.empty((len(flat_h), 3), dtype=float)
    projected_over = np.empty(len(flat_h), dtype=float)
    for index, (home_rate, away_rate) in enumerate(zip(flat_h, flat_a, strict=True)):
        matrix = scoreline_matrix(home_rate, away_rate, rho)
        projections[index] = project_1x2(matrix)
        projected_over[index] = project_ou(matrix)[0]
    return {
        "rho": float(rho),
        "lambda_h": flat_h,
        "lambda_a": flat_a,
        "projections": projections,
        "projected_over": projected_over,
        "tree": cKDTree(projections[:, :2]),
    }


def invert_1x2_grid(
    probabilities: np.ndarray,
    grid: dict,
) -> dict:
    """Invert many 1X2 rows against a fixed-rho scoreline grid."""
    probabilities = np.asarray(probabilities, dtype=float)
    distance, index = grid["tree"].query(probabilities[:, :2], workers=-1)
    recovered = grid["projections"][index]
    return {
        "lambda_h": grid["lambda_h"][index],
        "lambda_a": grid["lambda_a"][index],
        "rho": np.full(len(index), grid["rho"]),
        "loss": np.sum((recovered - probabilities) ** 2, axis=1),
        "max_projection_error": np.max(np.abs(recovered - probabilities), axis=1),
        "projected_over": grid["projected_over"][index],
        "grid_distance": distance,
    }
