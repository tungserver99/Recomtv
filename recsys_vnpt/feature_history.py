"""Deployment-scoped time windows for historical scorer features."""

from __future__ import annotations

LEGACY_RESEARCH_FEATURE_RECENT_HOURS = 30 * 24
LEGACY_RESEARCH_FEATURE_LONG_HOURS = 90 * 24


def resolve_feature_window_hours(
    time_train: int,
    time_valid: int,
    time_test: int,
    feature_recent_hours: int | None = None,
    feature_long_hours: int | None = None,
) -> tuple[int, int]:
    """Resolve bounded historical feature horizons without widening Prepare.

    The recent horizon defaults to one configured Train window. The long
    horizon defaults to the full configured temporal span and is always
    greater than recent. Feature builders consume only rows present in their
    input; these settings never cause additional data to be read.
    """
    recent = feature_recent_hours if feature_recent_hours is not None else time_train
    temporal_span = 3 * time_train + time_valid + time_test
    long = (
        feature_long_hours
        if feature_long_hours is not None
        else max(temporal_span, recent + 1)
    )
    for name, value in (
        ("feature_recent_hours", recent),
        ("feature_long_hours", long),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if long <= recent:
        raise ValueError("feature_long_hours must exceed feature_recent_hours")
    return recent, long
