import numpy as np
import pandas as pd
from types import SimpleNamespace

from recsys_vnpt.content_scorer import FEATURE_COLUMNS as CONTENT_FEATURE_COLUMNS
from recsys_vnpt.content_scorer import popularity_at
from recsys_vnpt.rule_scorer import FEATURE_COLUMNS as RULE_FEATURE_COLUMNS
from recsys_vnpt.rule_scorer import history_features


def test_rule_recent_and_long_features_use_configured_hours_and_cutoff():
    cutoff = pd.Timestamp("2025-02-20T12:00:00")
    interactions = pd.DataFrame(
        {
            "profile_id": ["p1"] * 4,
            "content_id": ["c1", "c2", "c3", "future"],
            "create_date": [
                cutoff - pd.Timedelta(hours=12),
                cutoff - pd.Timedelta(hours=48),
                cutoff - pd.Timedelta(hours=96),
                cutoff + pd.Timedelta(hours=1),
            ],
            "duration": [10.0, 20.0, 30.0, 100.0],
        }
    )
    membership = pd.DataFrame(
        {"content_id": ["c1", "c2", "c3", "future"], "rule_id": ["r1"] * 4}
    )
    rules = pd.DataFrame(
        {"rule_id": ["r1"], "rule_index": [0], "rule_catalog_contents": [4]}
    )

    features = history_features(
        interactions, cutoff, ["p1"], membership, rules,
        recent_hours=24, long_hours=72,
    )

    assert features.loc[0, "historical_rule_events"] == 3
    assert features.loc[0, "historical_rule_events_recent"] == 1
    assert features.loc[0, "historical_rule_events_long"] == 2
    assert features.loc[0, "historical_rule_watch_seconds_recent"] == 10
    assert features.loc[0, "historical_rule_watch_seconds_long"] == 30
    assert "historical_rule_events_30d" not in RULE_FEATURE_COLUMNS
    assert "historical_rule_events_90d" not in RULE_FEATURE_COLUMNS


def test_content_popularity_recent_uses_configured_hours_and_is_cutoff_safe():
    cutoff = pd.Timestamp("2025-02-20T12:00:00")
    interactions = pd.DataFrame(
        {
            "content_id": ["c1"] * 4,
            "create_date": [
                cutoff - pd.Timedelta(hours=12),
                cutoff - pd.Timedelta(hours=48),
                cutoff - pd.Timedelta(hours=96),
                cutoff + pd.Timedelta(hours=1),
            ],
        }
    )
    scope = SimpleNamespace(index={"c1": 0}, size=1)

    cumulative, recent = popularity_at(interactions, cutoff, scope, recent_hours=24)

    assert cumulative.tolist() == [3.0]
    assert recent.tolist() == [1.0]
    assert "pop_recent_log" in CONTENT_FEATURE_COLUMNS
    assert "pop_30d_log" not in CONTENT_FEATURE_COLUMNS
