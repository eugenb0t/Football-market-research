"""Bookmaker odds normalization and realizable return helpers."""

from __future__ import annotations

import numpy as np


def devig_1x2(odds: np.ndarray) -> np.ndarray:
    """Convert decimal 1X2 odds to proportional de-vigged probabilities."""
    values = np.asarray(odds, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Expected an array with shape (n_matches, 3)")
    if not np.isfinite(values).all() or (values <= 1.0).any():
        raise ValueError("Decimal odds must be finite and greater than 1")
    inverse = 1.0 / values
    return inverse / inverse.sum(axis=1, keepdims=True)


def expected_value(probabilities: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Return model EV for each outcome and match."""
    probabilities = np.asarray(probabilities, dtype=float)
    odds = np.asarray(odds, dtype=float)
    if probabilities.shape != odds.shape:
        raise ValueError("Probabilities and odds must have the same shape")
    return probabilities * odds - 1.0


def equal_stake_roi(
    selected_outcomes: np.ndarray,
    realized_outcomes: np.ndarray,
    selected_odds: np.ndarray,
) -> float:
    """Calculate equal-stake ROI for an already frozen bet selection."""
    selected = np.asarray(selected_outcomes)
    realized = np.asarray(realized_outcomes)
    odds = np.asarray(selected_odds, dtype=float)
    if not (len(selected) == len(realized) == len(odds)):
        raise ValueError("All bet arrays must have equal length")
    if len(selected) == 0:
        return float("nan")
    returns = np.where(selected == realized, odds - 1.0, -1.0)
    return float(returns.mean())
