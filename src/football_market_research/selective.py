"""Leakage-controlled selective evaluation for Stage 6."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .residual_model import mean_brier, one_hot_results


def weekly_selective_bootstrap(
    frame: pd.DataFrame,
    market_probs: np.ndarray,
    model_probs: np.ndarray,
    n_iterations: int = 2000,
    seed: int = 42,
) -> dict:
    y_true = one_hot_results(frame)
    blocks = pd.to_datetime(frame["date"]).dt.to_period("W").astype(str).to_numpy()
    block_indices = [np.flatnonzero(blocks == block) for block in np.unique(blocks)]
    rng = np.random.default_rng(seed)
    differences = np.empty(n_iterations)
    for iteration in range(n_iterations):
        chosen = rng.integers(0, len(block_indices), len(block_indices))
        index = np.concatenate([block_indices[value] for value in chosen])
        differences[iteration] = mean_brier(
            y_true[index], market_probs[index]
        ) - mean_brier(y_true[index], model_probs[index])
    point = mean_brier(y_true, market_probs) - mean_brier(y_true, model_probs)
    return {
        "point_estimate": float(point),
        "ci_low": float(np.percentile(differences, 2.5)),
        "ci_high": float(np.percentile(differences, 97.5)),
        "p_positive": float(np.mean(differences > 0)),
        "market_brier": mean_brier(y_true, market_probs),
        "model_brier": mean_brier(y_true, model_probs),
    }


def conditional_edge(
    frame: pd.DataFrame,
    selection_mask: np.ndarray | pd.Series,
    model_probs: np.ndarray,
    market_probs: np.ndarray,
    min_matches: int = 150,
) -> dict:
    mask = np.asarray(selection_mask, dtype=bool)
    selected = frame.loc[mask].copy()
    if len(selected) < min_matches:
        return {"status": "too_few", "n_selected": int(len(selected))}
    stats = weekly_selective_bootstrap(
        selected,
        np.asarray(market_probs)[mask],
        np.asarray(model_probs)[mask],
    )
    return {
        "status": "ok",
        "n_selected": int(len(selected)),
        "selection_rate": float(len(selected) / len(frame)),
        **stats,
    }


def choose_train_quantile(
    train: pd.DataFrame,
    score_column: str,
    model_probs: np.ndarray,
    market_probs: np.ndarray,
    quantiles: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
    min_matches: int = 200,
) -> dict | None:
    """Choose a high-score zone on train only."""
    candidates = []
    for quantile in quantiles:
        threshold = float(train[score_column].quantile(quantile))
        mask = train[score_column].to_numpy(float) >= threshold
        result = conditional_edge(
            train, mask, model_probs, market_probs, min_matches=min_matches
        )
        if result.get("status") != "ok":
            continue
        candidates.append(
            {
                "quantile": quantile,
                "threshold": threshold,
                **result,
            }
        )
    if not candidates:
        return None
    return max(candidates, key=lambda row: row["point_estimate"])


def weekly_group_separation(
    frame: pd.DataFrame,
    value_column: str,
    group_column: str,
    n_iterations: int = 2000,
    seed: int = 42,
) -> dict:
    """Mean(high)-mean(low), resampling calendar weeks jointly."""
    values = frame[value_column].to_numpy(float)
    groups = frame[group_column].to_numpy(bool)
    blocks = pd.to_datetime(frame["date"]).dt.to_period("W").astype(str).to_numpy()
    block_indices = [np.flatnonzero(blocks == block) for block in np.unique(blocks)]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_iterations):
        chosen = rng.integers(0, len(block_indices), len(block_indices))
        index = np.concatenate([block_indices[value] for value in chosen])
        sampled_groups = groups[index]
        if sampled_groups.all() or not sampled_groups.any():
            continue
        samples.append(
            float(
                values[index][sampled_groups].mean()
                - values[index][~sampled_groups].mean()
            )
        )
    samples = np.asarray(samples)
    point = float(values[groups].mean() - values[~groups].mean())
    return {
        "point_estimate": point,
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "p_positive": float(np.mean(samples > 0)),
        "high_mean": float(values[groups].mean()),
        "low_mean": float(values[~groups].mean()),
        "high_n": int(groups.sum()),
        "low_n": int((~groups).sum()),
    }
