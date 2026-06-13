from __future__ import annotations

import pandas as pd

from football_market_research.point_in_time import audit_feature_availability


def test_post_kickoff_information_is_removed() -> None:
    frame = pd.DataFrame(
        {
            "published": ["2021-01-01 10:00", "2021-01-02 14:00"],
            "kickoff": ["2021-01-01 12:00", "2021-01-02 12:00"],
        }
    )
    clean, audit = audit_feature_availability(frame, "published", "kickoff", "news")
    assert len(clean) == 1
    assert audit["leaked_rows"] == 1
