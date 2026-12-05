import pandas as pd

from recsys_vnpt.temporal import (
    derive_relative_temporal_windows,
    label_contract_fit_cutoff,
    resolve_temporal_reference,
)


def test_temporal_reference_prefers_explicit_cutoff_over_last_observed_event():
    cutoff = "2025-02-20T23:59:10+07:00"
    last_event = pd.Timestamp("2025-02-20 13:50:00")

    reference = resolve_temporal_reference(cutoff, pd.Series([last_event]))

    assert reference == pd.Timestamp("2025-02-20 23:59:10")
    windows = derive_relative_temporal_windows(reference, 72, 24, 24)
    fit_cutoff = label_contract_fit_cutoff(
        reference, policy="pre_test", time_train=72, time_valid=24, time_test=24
    )
    assert windows[-1].label_end == reference
    assert fit_cutoff == windows[-1].label_start - pd.Timedelta(1, unit="ns")


def test_temporal_reference_falls_back_to_last_event_without_explicit_cutoff():
    events = pd.Series(
        [pd.Timestamp("2025-02-20 13:50:00"), pd.Timestamp("2025-02-20 14:10:00")]
    )

    assert resolve_temporal_reference(None, events) == pd.Timestamp(
        "2025-02-20 14:10:00"
    )


def test_pre_test_label_fit_ends_immediately_before_test_start():
    end = pd.Timestamp("2025-02-20 13:27:41.123456789")
    windows = derive_relative_temporal_windows(end, time_train=72, time_valid=24, time_test=24)
    cutoff = label_contract_fit_cutoff(
        end, policy="pre_test", time_train=72, time_valid=24, time_test=24
    )
    assert cutoff == windows[-1].label_start - pd.Timedelta(1, unit="ns")
    assert cutoff < windows[-1].label_start
    assert (windows[1].label_start - windows[0].label_start).total_seconds() == 72 * 3600
    assert (windows[-1].label_end - windows[-1].label_start).total_seconds() == 24 * 3600


def test_legacy_label_fit_cutoff_keeps_old_twenty_day_rule():
    end = pd.Timestamp("2025-02-20 13:27:41")
    assert label_contract_fit_cutoff(end, policy="legacy_20d") == pd.Timestamp("2025-01-31 23:59:59.999999999")


def test_prepare_preserves_timezone_offset_when_passing_cutoff_to_canonical(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from datetime import datetime, timezone
    from types import SimpleNamespace

    from recsys_vnpt import batch_runner, pipeline_v2
    from recsys_vnpt.batch_contracts import BatchConfig

    roots = {
        name: str(tmp_path / name)
        for name in ("incoming_root", "work_root", "delivery_root", "model_registry")
    }
    config = BatchConfig(**roots, data_end_at="2025-02-20T23:59:10+07:00")
    manifest = SimpleNamespace(
        batch_id="batch",
        source_format="vnpt",
        batch_started_at=datetime(2026, 12, 2, tzinfo=timezone.utc),
    )
    captured = {}

    # _roots is stubbed below to isolate this argument-passing test, so clear
    # the variables that the real context manager would normally restore.
    for name in (
        "RECSYS_VNPT_WATCH_MODE", "RECSYS_VNPT_WATCH_LOOKBACK_DAYS",
        "RECSYS_VNPT_PREPARE_HISTORY_HOURS", "RECSYS_VNPT_TEMPORAL_HISTORY_HOURS",
        "RECSYS_VNPT_PREPARE_FEATURE_WARMUP_HOURS", "RECSYS_VNPT_PREPARE_STATE_ROOT",
        "RECSYS_VNPT_PARTITION_LATE_DAYS", "RECSYS_VNPT_PROFILE_REGISTRY",
        "RECSYS_VNPT_PROFILE_REGISTRY_MODE", "RECSYS_VNPT_LABEL_FIT_POLICY",
        "RECSYS_VNPT_TIME_TRAIN", "RECSYS_VNPT_TIME_VALID", "RECSYS_VNPT_TIME_TEST",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setattr(batch_runner, "_roots", lambda *args, **kwargs: nullcontext())

    def capture_cutoff(*args, **kwargs):
        import os
        captured["cutoff"] = os.environ["RECSYS_VNPT_DATA_END_AT"]

    monkeypatch.setattr(pipeline_v2, "prepare_canonical_project", capture_cutoff)
    monkeypatch.setattr(pipeline_v2, "build_temporal_project", lambda *args, **kwargs: None)

    batch_runner._prepare(config, manifest, data_root=tmp_path / "artifacts")

    assert captured["cutoff"] == "2025-02-20T23:59:10+07:00"
