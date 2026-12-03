from __future__ import annotations

import zlib
import json
import os
from pathlib import Path
import shutil

import pandas as pd
import pytest

import recsys_vnpt.prepare as prepare
from recsys_vnpt.prepare import (
    _iter_duration_chunks,
    _prepare_watch_file_cache,
    _stream_duration_dataset,
)


def test_canonical_partition_cache_recognizes_writer_shard_names(tmp_path):
    output = tmp_path / "canonical"
    playback_part = output / "playback_events_by_date" / "event_date=2025-02-20" / "part-00000.parquet"
    interaction_part = output / "interactions_by_date" / "event_date=2025-02-20" / "part-00000.parquet"
    playback_part.parent.mkdir(parents=True)
    interaction_part.parent.mkdir(parents=True)
    playback_part.touch()
    interaction_part.touch()

    assert prepare._canonical_partition_cache_ready(output)
from recsys_vnpt.vnpt_reader import PREPARE_WATCH_COLUMNS, read_watch_history


WATCH_COLUMNS = [
    "content_id", "content_name", "content_type", "create_date", "duration", "member_id",
    "recommendation", "sub_content_name", "username", "request_id", "profile_id", "uuid",
    "date_time", "refer_path", "filename_date",
]


def _row(**values):
    base = {
        "content_id": "00042", "content_name": "Title", "content_type": "2",
        "create_date": "2026-11-23 10:01:02", "duration": "30.5", "member_id": "00009",
        "recommendation": "r1", "sub_content_name": "Episode", "username": "User",
        "request_id": "00077", "profile_id": "00007", "uuid": "00088",
        "date_time": "2026-11-23 10:00:59", "refer_path": "/home", "filename_date": "20261123",
    }
    base.update(values)
    return [base[column] for column in WATCH_COLUMNS]


def _write_partition(root, partition, name, rows):
    folder = root / "watch_history_v2" / partition
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_header.csv").write_text("|".join(WATCH_COLUMNS), encoding="utf-8")
    payload = "".join("|".join(row) + "\n" for row in rows)
    (folder / name).write_bytes(zlib.compress(payload.encode("utf-8")))
    return folder / name


def test_fast_reader_keeps_projection_types_and_pipe_recovery(tmp_path, monkeypatch):
    exact = _row()
    _write_partition(tmp_path, "data_date=20261123", "part.deflate", [exact])
    import recsys_vnpt.vnpt_reader as reader

    monkeypatch.setattr(reader, "_watch_candidate", lambda *args: pytest.fail("exact-width rows must use fast path"))
    frames = list(read_watch_history(tmp_path, chunk_size=1, projection=PREPARE_WATCH_COLUMNS))
    assert len(frames) == 1
    first = frames[0].iloc[0]
    assert first["profile_id"] == "00007"
    assert first["content_id"] == "00042"
    assert first["duration"] == 30.5
    assert first["create_date"] == pd.Timestamp("2026-11-23 10:01:02")
    assert first["date_time"] == pd.Timestamp("2026-11-23 10:00:59")
    assert "content_name" not in frames[0]
    monkeypatch.undo()
    recovered_root = tmp_path / "recovered"
    _write_partition(recovered_root, "data_date=20261123", "part.deflate", [_row(content_name="Title | Live", content_id="00043")])
    recovered = next(read_watch_history(recovered_root, projection=PREPARE_WATCH_COLUMNS)).iloc[0]
    assert recovered["content_id"] == "00043"


def test_per_file_cache_hit_and_header_or_parser_change_invalidates(tmp_path, monkeypatch, request):
    path = _write_partition(tmp_path / "source", "data_date=20261123", "a.deflate", [_row()])
    cache_root = Path.cwd() / ".test-vnpt-watch-cache"
    shutil.rmtree(cache_root, ignore_errors=True)
    request.addfinalizer(lambda: shutil.rmtree(cache_root, ignore_errors=True))
    first = _prepare_watch_file_cache(str(tmp_path / "source"), str(path), str(cache_root), False)
    marker_payload = json.loads((Path(first["directory"]) / "success.json").read_text(encoding="utf-8"))
    assert all((Path(first["directory"]) / name).is_file() for name in [*marker_payload["parts"], marker_payload["mapping_counts"]])
    pair_stats = pd.read_parquet(Path(first["directory"]) / marker_payload["mapping_counts"])
    assert set(pair_stats["kind"]) == {"raw_username", "username", "member"}
    assert pair_stats["mapping_interactions"].eq(1).all()
    second = _prepare_watch_file_cache(str(tmp_path / "source"), str(path), str(cache_root), False)
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    header = path.parent / "_header.csv"
    header.write_text(header.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    third = _prepare_watch_file_cache(str(tmp_path / "source"), str(path), str(cache_root), False)
    assert third["cache_hit"] is False
    assert third["directory"] != first["directory"]
    monkeypatch.setattr(prepare, "VNPT_WATCH_CACHE_VERSION", "new-parser-version")
    fourth = _prepare_watch_file_cache(str(tmp_path / "source"), str(path), str(cache_root), False)
    assert fourth["cache_hit"] is False
    assert fourth["directory"] != third["directory"]


def test_failed_worker_does_not_publish_cache(tmp_path, monkeypatch, request):
    path = _write_partition(tmp_path / "source", "data_date=20261123", "a.deflate", [_row()])
    cache_root = Path.cwd() / ".test-vnpt-failure-cache"
    shutil.rmtree(cache_root, ignore_errors=True)
    request.addfinalizer(lambda: shutil.rmtree(cache_root, ignore_errors=True))
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("synthetic write failure")))
    with pytest.raises(OSError, match="synthetic write failure"):
        _prepare_watch_file_cache(str(tmp_path / "source"), str(path), str(cache_root), False)
    assert list(cache_root.iterdir()) == []


def test_spawn_workers_read_multiple_files_in_stable_order(tmp_path, monkeypatch, request):
    source = tmp_path / "source"
    for table in ("it_customer_info", "vmp_content_movie_info_updated", "vmp_content_music_info_updated", "vmp_content_vod_info_updated", "tag_definitions", "content_tags", "recommend_rule_full_info"):
        (source / table).mkdir(parents=True, exist_ok=True)
    _write_partition(source, "data_date=20261123", "a.deflate", [_row(content_id="00001", profile_id="00001")])
    _write_partition(source, "data_date=20261124", "b.deflate", [_row(content_id="00002", profile_id="00002")])
    monkeypatch.setenv("RECSYS_VNPT_SOURCE_ROOT", str(source))
    cache_work = Path.cwd() / ".test-vnpt-spawn-work"
    shutil.rmtree(cache_work, ignore_errors=True)
    request.addfinalizer(lambda: shutil.rmtree(cache_work, ignore_errors=True))
    monkeypatch.setenv("RECSYS_VNPT_WORK_ROOT", str(cache_work))
    monkeypatch.setenv("RECSYS_VNPT_PREPARE_WORKERS", "2")
    events = []
    frames = list(_iter_duration_chunks(tmp_path, max_rows=None, progress_callback=lambda event, **fields: events.append((event, fields))))
    assert [frame.iloc[0]["content_id"] for frame in frames] == ["00001", "00002"]
    assert [frame.iloc[0]["profile_id"] for frame in frames] == ["00001", "00002"]
    chunk_events = [fields for event, fields in events if event == "duration_chunk"]
    assert [event["source_partition"] for event in chunk_events] == ["data_date=20261123", "data_date=20261124"]


def test_streamed_prepare_writes_parquet_without_serializing_cache_metadata(tmp_path, monkeypatch, request):
    source = tmp_path / "source"
    for table in ("it_customer_info", "vmp_content_movie_info_updated", "vmp_content_music_info_updated", "vmp_content_vod_info_updated", "tag_definitions", "content_tags", "recommend_rule_full_info"):
        (source / table).mkdir(parents=True, exist_ok=True)
    _write_partition(source, "data_date=20261123", "a.deflate", [_row()])
    monkeypatch.setenv("RECSYS_VNPT_SOURCE_ROOT", str(source))
    cache_work = Path.cwd() / ".test-vnpt-stream-work"
    shutil.rmtree(cache_work, ignore_errors=True)
    request.addfinalizer(lambda: shutil.rmtree(cache_work, ignore_errors=True))
    monkeypatch.setenv("RECSYS_VNPT_WORK_ROOT", str(cache_work))
    monkeypatch.setenv("RECSYS_VNPT_PREPARE_WORKERS", "1")
    for name in (
        "RECSYS_VNPT_WATCH_MODE", "RECSYS_VNPT_DATA_END_AT",
        "RECSYS_VNPT_PREPARE_HISTORY_HOURS", "RECSYS_VNPT_WATCH_LOOKBACK_DAYS",
        "RECSYS_VNPT_TEMPORAL_HISTORY_HOURS", "RECSYS_VNPT_PREPARE_FEATURE_WARMUP_HOURS",
        "RECSYS_VNPT_PREPARE_STATE_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)

    output = tmp_path / "output"
    streamed = _stream_duration_dataset(tmp_path, output / "interactions.parquet", output / "interactions_by_date")

    interactions = pd.read_parquet(output / "interactions.parquet")
    assert streamed.interaction_rows == 1
    assert interactions.loc[0, "profile_id"] == "00007"
    assert streamed.username_counts.loc[0, "username"] == "user"


def test_recent_prepare_reuses_file_cache_and_state_across_batch_artifact_roots(tmp_path, monkeypatch):
    source = tmp_path / "source"
    for table in (
        "it_customer_info", "vmp_content_movie_info_updated",
        "vmp_content_music_info_updated", "vmp_content_vod_info_updated",
        "tag_definitions", "content_tags", "recommend_rule_full_info",
    ):
        (source / table).mkdir(parents=True, exist_ok=True)
    _write_partition(
        source, "data_date=20250221", "part.deflate",
        [_row(create_date="2025-02-21 12:00:00")],
    )
    monkeypatch.setenv("RECSYS_VNPT_SOURCE_ROOT", str(source))
    monkeypatch.setenv("RECSYS_VNPT_WORK_ROOT", str(tmp_path / "work"))
    monkeypatch.setenv("RECSYS_VNPT_PREPARE_STATE_ROOT", str(tmp_path / "work" / "prepare_state" / "all"))
    monkeypatch.setenv("RECSYS_VNPT_PREPARE_WORKERS", "1")
    monkeypatch.setenv("RECSYS_VNPT_WATCH_MODE", "recent")
    monkeypatch.setenv("RECSYS_VNPT_PREPARE_HISTORY_HOURS", "264")
    monkeypatch.setenv("RECSYS_VNPT_TEMPORAL_HISTORY_HOURS", "264")
    monkeypatch.setenv("RECSYS_VNPT_PREPARE_FEATURE_WARMUP_HOURS", "0")
    monkeypatch.setenv("RECSYS_VNPT_PARTITION_LATE_DAYS", "0")
    monkeypatch.setenv("RECSYS_VNPT_DATA_END_AT", "2025-02-21T23:59:10+07:00")
    state_root = Path(os.environ["RECSYS_VNPT_PREPARE_STATE_ROOT"])
    first_root = tmp_path / "batch_one"
    first = _stream_duration_dataset(
        tmp_path, first_root / "interactions.parquet", first_root / "interactions_by_date"
    )
    state_root.mkdir(parents=True, exist_ok=True)
    (state_root / "incremental_prepare_state.json").write_text(
        json.dumps({"files": first.watch_read_plan["source_files"]}), encoding="utf-8"
    )

    second_root = tmp_path / "batch_two"
    second = _stream_duration_dataset(
        tmp_path, second_root / "interactions.parquet", second_root / "interactions_by_date"
    )

    assert len(second.watch_read_plan["unchanged_files"]) == 1
    assert second.watch_read_plan["normalized_cache_files_reused"] == 1
    assert second.watch_read_plan["raw_files_parsed"] == 0
    assert len(list((second_root / "interactions_by_date").glob("event_date=*/part-*.parquet"))) == 1
