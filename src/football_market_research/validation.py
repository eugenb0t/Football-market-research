"""Statistical gates used by the research protocol."""

from __future__ import annotations

import numpy as np


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Return monotone Benjamini-Hochberg adjusted q-values."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must be a one-dimensional array in [0, 1]")
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def passes_edge_gate(
    improvement: float,
    p_positive: float,
    q_value: float,
    *,
    minimum_improvement: float = 0.002,
    minimum_probability: float = 0.90,
    maximum_q: float = 0.05,
) -> bool:
    """Apply the preregistered practical and statistical edge gate."""
    return bool(
        improvement > minimum_improvement
        and p_positive > minimum_probability
        and q_value < maximum_q
    )
