"""Shared forecasting metrics and bootstrap uncertainty estimates."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss


def brier_1x2(
    y_true_home,
    y_true_draw,
    y_true_away,
    y_pred_home,
    y_pred_draw,
    y_pred_away,
) -> float:
    return float(
        brier_score_loss(y_true_home, y_pred_home)
        + brier_score_loss(y_true_draw, y_pred_draw)
        + brier_score_loss(y_true_away, y_pred_away)
    )


def rps(y_true_probs: np.ndarray, y_pred_probs: np.ndarray) -> float:
    cumulative_diff_sq = np.sum(
        (np.cumsum(y_pred_probs, axis=1) - np.cumsum(y_true_probs, axis=1)) ** 2,
        axis=1,
    )
    return float(np.mean(cumulative_diff_sq / (y_pred_probs.shape[1] - 1)))


def closing_line_value(pred_odds: np.ndarray, closing_odds: np.ndarray) -> float:
    return float(np.mean(1.0 / pred_odds - 1.0 / closing_odds))


def bootstrap_improvement(
    y_true_outcomes,
    baseline_probs,
    adjusted_probs,
    n_iterations: int = 1000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true_outcomes)
    baseline = np.asarray(baseline_probs)
    adjusted = np.asarray(adjusted_probs)
    n = len(y_true)
    diffs = np.empty(n_iterations)
    for iteration in range(n_iterations):
        idx = rng.choice(n, n, replace=True)
        baseline_loss = brier_score_loss(y_true[idx], baseline[idx])
        adjusted_loss = brier_score_loss(y_true[idx], adjusted[idx])
        diffs[iteration] = baseline_loss - adjusted_loss
    return _summarize_bootstrap(diffs)


def bootstrap_1x2_improvement(
    y_true: np.ndarray,
    baseline_probs: np.ndarray,
    adjusted_probs: np.ndarray,
    n_iterations: int = 1000,
    seed: int = 42,
) -> dict:
    """Bootstrap total 1X2 Brier improvement by resampling matches."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    baseline = np.asarray(baseline_probs, dtype=float)
    adjusted = np.asarray(adjusted_probs, dtype=float)
    n = len(y_true)
    diffs = np.empty(n_iterations)
    for iteration in range(n_iterations):
        idx = rng.choice(n, n, replace=True)
        base = np.mean(np.sum((baseline[idx] - y_true[idx]) ** 2, axis=1))
        adj = np.mean(np.sum((adjusted[idx] - y_true[idx]) ** 2, axis=1))
        diffs[iteration] = base - adj
    return _summarize_bootstrap(diffs)


def _summarize_bootstrap(diffs: np.ndarray) -> dict:
    return {
        "point_estimate": float(np.mean(diffs)),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_positive": float((diffs > 0).mean()),
    }


def is_significant(bootstrap_result: dict, min_p_positive: float = 0.75) -> bool:
    return bootstrap_result["p_positive"] >= min_p_positive
