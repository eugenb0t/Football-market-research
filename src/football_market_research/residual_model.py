"""Train-only market-offset models and robust validation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .metrics import bootstrap_1x2_improvement


@dataclass
class ResidualModelResult:
    adjusted_probs: np.ndarray
    l2: float
    beta: np.ndarray
    feature_means: np.ndarray
    feature_scales: np.ndarray
    inner_brier: float


def one_hot_results(frame: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            (frame["result"] == "H").astype(float),
            (frame["result"] == "D").astype(float),
            (frame["result"] == "A").astype(float),
        ]
    )


def mean_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean(np.sum((np.asarray(probs) - np.asarray(y_true)) ** 2, axis=1)))


def _softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - scores.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _fit_beta(
    x: np.ndarray,
    base_probs: np.ndarray,
    y: np.ndarray,
    l2: float,
) -> np.ndarray:
    n_features = x.shape[1]
    base_logits = np.log(np.clip(base_probs, 1e-8, 1.0))

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        beta = flat.reshape(n_features, 3)
        probs = _softmax(base_logits + x @ beta)
        loss = -float(np.mean(np.sum(y * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))
        loss += 0.5 * l2 * float(np.sum(beta * beta))
        gradient = (x.T @ (probs - y)) / len(x) + l2 * beta
        return loss, gradient.ravel()

    fitted = minimize(
        objective,
        np.zeros(n_features * 3, dtype=float),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-11},
    )
    if not fitted.success:
        raise RuntimeError(f"Residual model failed: {fitted.message}")
    return fitted.x.reshape(n_features, 3)


def fit_market_offset(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str],
    l2_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0),
) -> ResidualModelResult:
    """Select regularization on the last 20% of train, then refit full train."""
    ordered = train.sort_values(["date", "match_id_fduk"]).copy()
    split_index = max(int(len(ordered) * 0.8), 1)
    fit = ordered.iloc[:split_index]
    inner = ordered.iloc[split_index:]
    if len(inner) < 200:
        raise ValueError("At least 200 inner-validation matches are required")

    means = fit[feature_columns].mean().to_numpy(dtype=float)
    scales = fit[feature_columns].std(ddof=0).replace(0.0, 1.0).to_numpy(dtype=float)
    fit_x = (fit[feature_columns].to_numpy(dtype=float) - means) / scales
    inner_x = (inner[feature_columns].to_numpy(dtype=float) - means) / scales
    fit_base = fit[["implied_home", "implied_draw", "implied_away"]].to_numpy(float)
    inner_base = inner[["implied_home", "implied_draw", "implied_away"]].to_numpy(float)
    fit_y = one_hot_results(fit)
    inner_y = one_hot_results(inner)

    candidates = []
    for l2 in l2_grid:
        beta = _fit_beta(fit_x, fit_base, fit_y, l2)
        adjusted = _softmax(np.log(np.clip(inner_base, 1e-8, 1.0)) + inner_x @ beta)
        candidates.append((mean_brier(inner_y, adjusted), l2))
    inner_brier, best_l2 = min(candidates)

    means = ordered[feature_columns].mean().to_numpy(dtype=float)
    scales = (
        ordered[feature_columns].std(ddof=0).replace(0.0, 1.0).to_numpy(dtype=float)
    )
    train_x = (ordered[feature_columns].to_numpy(dtype=float) - means) / scales
    val_x = (validation[feature_columns].to_numpy(dtype=float) - means) / scales
    train_base = ordered[["implied_home", "implied_draw", "implied_away"]].to_numpy(
        float
    )
    val_base = validation[["implied_home", "implied_draw", "implied_away"]].to_numpy(
        float
    )
    beta = _fit_beta(train_x, train_base, one_hot_results(ordered), best_l2)
    adjusted = _softmax(np.log(np.clip(val_base, 1e-8, 1.0)) + val_x @ beta)
    return ResidualModelResult(
        adjusted_probs=adjusted,
        l2=float(best_l2),
        beta=beta,
        feature_means=means,
        feature_scales=scales,
        inner_brier=float(inner_brier),
    )


def weekly_block_bootstrap(
    frame: pd.DataFrame,
    baseline_probs: np.ndarray,
    adjusted_probs: np.ndarray,
    n_iterations: int = 2000,
    seed: int = 42,
) -> dict:
    """Resample calendar-week blocks to preserve local temporal dependence."""
    y_true = one_hot_results(frame)
    dates = pd.to_datetime(frame["date"])
    blocks = dates.dt.to_period("W").astype(str).to_numpy()
    unique_blocks = np.unique(blocks)
    block_indices = [np.flatnonzero(blocks == block) for block in unique_blocks]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_iterations)
    for iteration in range(n_iterations):
        selected = rng.integers(0, len(block_indices), size=len(block_indices))
        idx = np.concatenate([block_indices[value] for value in selected])
        base = mean_brier(y_true[idx], baseline_probs[idx])
        adjusted = mean_brier(y_true[idx], adjusted_probs[idx])
        diffs[iteration] = base - adjusted
    return {
        "point_estimate": mean_brier(y_true, baseline_probs)
        - mean_brier(y_true, adjusted_probs),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_positive": float((diffs > 0).mean()),
    }


def iid_bootstrap_check(
    frame: pd.DataFrame,
    baseline_probs: np.ndarray,
    adjusted_probs: np.ndarray,
) -> dict:
    return bootstrap_1x2_improvement(
        one_hot_results(frame), baseline_probs, adjusted_probs, n_iterations=2000
    )
