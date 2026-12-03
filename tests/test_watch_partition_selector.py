from datetime import datetime, timezone

import pytest
import pandas as pd

from recsys_vnpt.watch_partition_selector import select_watch_files


def test_recent_selects_only_in_range_partitions_newest_first_and_keeps_unknown(tmp_path):
    root = tmp_path / "watch_history_v2"
    paths = [
        root / "data_date=20250220" / "000.deflate",
        root / "data_date=20250219" / "001.parquet",
        root / "data_date=20250101" / "002.deflate",
        root / "misc" / "003.deflate",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    plan = select_watch_files(
        root, mode="recent", cutoff=datetime(2025, 2, 20, 23, tzinfo=timezone.utc),
        lookback_days=2, late_days=0,
    )

    assert [path.name for path in plan.selected_files] == ["000.deflate", "001.parquet", "003.deflate"]
    assert [path.name for path in plan.skipped_files] == ["002.deflate"]
    assert plan.unknown_partition_files == (paths[3],)


def test_full_keeps_stable_inventory(tmp_path):
    root = tmp_path / "watch"
    for name in ("b.deflate", "a.parquet"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    plan = select_watch_files(root, mode="full")
    assert [path.name for path in plan.selected_files] == ["a.parquet", "b.deflate"]


def test_recent_requires_cutoff_and_positive_lookback(tmp_path):
    with pytest.raises(ValueError, match="explicit effective data cutoff"):
        select_watch_files(tmp_path, mode="recent", lookback_days=30)
    with pytest.raises(ValueError, match="exactly one of lookback_days or lookback_hours"):
        select_watch_files(tmp_path, mode="recent", cutoff=datetime.now(timezone.utc), lookback_days=None)


def test_recent_hour_window_uses_exact_start_and_rejects_unknown_partitions(tmp_path):
    root = tmp_path / "watch_history_v2"
    in_range = root / "data_date=20250209" / "001.deflate"
    too_old = root / "data_date=20250208" / "002.deflate"
    for path in (in_range, too_old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    plan = select_watch_files(
        root, mode="recent", cutoff=datetime(2025, 2, 20, 23, 59, 10),
        lookback_hours=264, late_days=0, reject_unknown=True,
    )
    assert plan.selected_files == (in_range,)
    assert plan.start_at == datetime(2025, 2, 9, 23, 59, 10)

    unknown = root / "misc" / "003.deflate"
    unknown.parent.mkdir(parents=True)
    unknown.touch()
    with pytest.raises(ValueError, match="cannot prove the time range for 1 unpartitioned files"):
        select_watch_files(
            root, mode="recent", cutoff=datetime(2025, 2, 20, 23, 59, 10),
            lookback_hours=264, late_days=0, reject_unknown=True,
        )


def test_duration_iterator_passes_only_the_selected_files_to_deflate_reader(tmp_path, monkeypatch):
    from recsys_vnpt import prepare

    source = tmp_path / "watch_history_v2"
    selected = source / "data_date=20250220" / "001.deflate"
    skipped = source / "data_date=20250101" / "002.deflate"
    for path in (selected, skipped):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(prepare, "source_root", lambda _: source.parent)
    monkeypatch.setattr(prepare, "detect_data_format", lambda _: "vnpt")
    calls = []

    def fake_reader(root, **kwargs):
        calls.extend(kwargs["files"])
        yield pd.DataFrame({
            "profile_id": ["p"], "username": ["u"], "content_id": ["c"],
            "duration": [10], "create_date": ["2025-02-20T10:00:00"],
        })

    monkeypatch.setattr("recsys_vnpt.vnpt_reader.read_watch_history", fake_reader)
    chunks = list(prepare._iter_duration_chunks(tmp_path, max_rows=10, selected_files=[selected]))

    assert calls == [selected]
    assert len(chunks) == 1
