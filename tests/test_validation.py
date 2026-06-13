from __future__ import annotations

import numpy as np

from football_market_research.validation import (
    benjamini_hochberg,
    passes_edge_gate,
)


def test_bh_q_values_are_mapped_to_original_order() -> None:
    q_values = benjamini_hochberg(np.array([0.04, 0.001, 0.02]))
    np.testing.assert_allclose(q_values, [0.04, 0.003, 0.03])


def test_edge_gate_requires_practical_effect() -> None:
    assert not passes_edge_gate(0.0005, 0.99, 0.01)
    assert passes_edge_gate(0.0021, 0.95, 0.01)


def test_bh_rejects_invalid_probabilities() -> None:
    with np.testing.assert_raises(ValueError):
        benjamini_hochberg(np.array([0.2, 1.2]))
