"""Point-in-time checks for timestamped pre-match information."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def audit_feature_availability(
    feature_df: pd.DataFrame,
    info_timestamp_col: str,
    kickoff_col: str,
    feature_name: str,
) -> tuple[pd.DataFrame, dict]:
    frame = feature_df.copy()
    frame[info_timestamp_col] = pd.to_datetime(
        frame[info_timestamp_col], utc=True, errors="coerce"
    )
    frame[kickoff_col] = pd.to_datetime(frame[kickoff_col], utc=True, errors="coerce")
    comparable = frame.dropna(subset=[info_timestamp_col, kickoff_col])
    leaked = comparable[comparable[info_timestamp_col] >= comparable[kickoff_col]]
    valid = comparable[comparable[info_timestamp_col] < comparable[kickoff_col]].copy()
    lead_hours = (
        valid[kickoff_col] - valid[info_timestamp_col]
    ).dt.total_seconds() / 3600.0
    audit = {
        "feature": feature_name,
        "rows": int(len(comparable)),
        "valid_rows": int(len(valid)),
        "leaked_rows": int(len(leaked)),
        "median_lead_hours": float(lead_hours.median()) if len(valid) else None,
        "min_lead_hours": float(lead_hours.min()) if len(valid) else None,
    }
    if len(leaked):
        logger.warning(f"[{feature_name}] Dropped {len(leaked)} post-kickoff rows")
    return valid, audit
