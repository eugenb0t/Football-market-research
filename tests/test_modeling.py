from __future__ import annotations

import numpy as np
import pandas as pd

from football_market_research.demo import make_synthetic_matches, run_demo
from football_market_research.modeling import (
    blend_with_market,
    temperature_scale,
)
from football_market_research.residual_model import fit_market_offset


def test_probability_transforms_remain_normalized() -> None:
    model = np.array([[0.6, 0.25, 0.15], [0.2, 0.3, 0.5]])
    market = np.array([[0.5, 0.3, 0.2], [0.25, 0.3, 0.45]])
    calibrated = temperature_scale(model, 0.9)
    blended = blend_with_market(calibrated, market, 0.35)
    np.testing.assert_allclose(blended.sum(axis=1), 1.0)
    assert (blended > 0).all()


def test_validation_targets_do_not_change_predictions() -> None:
    frame = make_synthetic_matches(1550, seed=11)
    train = frame.iloc[:1250]
    validation = frame.iloc[1250:].copy()
    changed = validation.copy()
    changed["result"] = "H"
    first = fit_market_offset(train, validation, ["form_gap"])
    second = fit_market_offset(train, changed, ["form_gap"])
    np.testing.assert_allclose(first.adjusted_probs, second.adjusted_probs)


def test_dates_are_chronological() -> None:
    frame = make_synthetic_matches(20)
    assert pd.to_datetime(frame["date"]).is_monotonic_increasing


def test_public_demo_runs_end_to_end() -> None:
    result = run_demo()
    assert result["point_in_time_audit"]["leaked_rows"] == 0
    assert result["scoreline_sanity_passed"]
    assert result["validation_matches"] == 350
