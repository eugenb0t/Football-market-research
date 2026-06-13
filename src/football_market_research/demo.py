"""Reproducible end-to-end demonstration on synthetic match data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .point_in_time import audit_feature_availability
from .residual_model import fit_market_offset, weekly_block_bootstrap
from .scoreline import synthetic_sanity


def make_synthetic_matches(
    n: int = 1800,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Create chronological matches with a small hidden residual signal."""
    rng = np.random.default_rng(seed)
    raw_market = rng.gamma(shape=3.0, scale=1.0, size=(n, 3))
    market = raw_market / raw_market.sum(axis=1, keepdims=True)
    form_gap = rng.normal(0.0, 1.0, n)

    logits = np.log(market)
    logits[:, 0] += 0.08 * form_gap
    logits[:, 2] -= 0.08 * form_gap
    true_probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    true_probs /= true_probs.sum(axis=1, keepdims=True)
    outcomes = np.array(["H", "D", "A"])[[rng.choice(3, p=row) for row in true_probs]]
    dates = pd.date_range("2016-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "match_id_fduk": [f"synthetic-{index:05d}" for index in range(n)],
            "result": outcomes,
            "implied_home": market[:, 0],
            "implied_draw": market[:, 1],
            "implied_away": market[:, 2],
            "form_gap": form_gap,
            "feature_published_at": dates - pd.Timedelta(hours=12),
            "kickoff_at": dates,
        }
    )


def run_demo() -> dict:
    frame = make_synthetic_matches()
    train = frame.iloc[:1450].copy()
    validation = frame.iloc[1450:].copy()

    clean, point_in_time_audit = audit_feature_availability(
        validation,
        "feature_published_at",
        "kickoff_at",
        "synthetic_form_gap",
    )
    model = fit_market_offset(train, clean, ["form_gap"])
    baseline = clean[["implied_home", "implied_draw", "implied_away"]].to_numpy(float)
    bootstrap = weekly_block_bootstrap(
        clean,
        baseline,
        model.adjusted_probs,
        n_iterations=500,
    )
    return {
        "train_matches": len(train),
        "validation_matches": len(clean),
        "selected_l2": model.l2,
        "point_in_time_audit": point_in_time_audit,
        "bootstrap": bootstrap,
        "scoreline_sanity_passed": all(row["passed"] for row in synthetic_sanity()),
    }


def main() -> None:
    result = run_demo()
    output = Path("artifacts/demo_result.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\nРезультат сохранен: {output}")


if __name__ == "__main__":
    main()
