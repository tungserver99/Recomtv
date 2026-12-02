from __future__ import annotations

import zlib

import pandas as pd

from recsys_vnpt.data_sources import load_user_metadata
from recsys_vnpt.prepare import (
    _content_sources,
    _iter_duration_chunks,
    _load_tags_content_tags_rules,
)


VNPT_TABLES = (
    "watch_history_v2",
    "it_customer_info",
    "vmp_content_movie_info_updated",
    "vmp_content_music_info_updated",
    "vmp_content_vod_info_updated",
    "tag_definitions",
    "content_tags",
    "recommend_rule_full_info",
)


def _write_partition(root, table, partition, columns, rows):
    folder = root / table / partition
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_header.csv").write_text("|".join(columns), encoding="utf-8")
    payload = "".join("|".join(map(str, row)) + "\n" for row in rows)
    (folder / "part.deflate").write_bytes(zlib.compress(payload.encode("utf-8")))


def _vnpt_root(root):
    for table in VNPT_TABLES:
        (root / table).mkdir(parents=True, exist_ok=True)
    return root


def test_user_and_watch_readers_feed_the_existing_prepare_schema(tmp_path, monkeypatch):
    root = _vnpt_root(tmp_path / "source")
    _write_partition(
        root,
        "it_customer_info",
        "data_month=202611",
        ["username", "province", "tentinh", "sex", "birthday", "package_code"],
        [["user-1", "01", "Hanoi", "F", "1990-01-01", "pkg-1"]],
    )
    _write_partition(
        root,
        "watch_history_v2",
        "data_date=20261115",
        ["profile_id", "username", "content_id", "duration", "create_date", "member_id"],
        [["0007", "user-1", "00042", "90", "2026-11-15 12:30:00", "0009"]],
    )
    monkeypatch.setenv("RECSYS_VNPT_SOURCE_ROOT", str(root))

    users = load_user_metadata(project_root=tmp_path)
    chunks = list(_iter_duration_chunks(tmp_path))

    assert list(users.columns[:6]) == ["username", "province", "tentinh", "sex", "birthday", "package_code"]
    assert chunks[0].loc[0, "profile_id"] == "0007"
    assert chunks[0].loc[0, "content_id"] == "00042"
    assert chunks[0].loc[0, "duration"] == 90
    assert pd.Timestamp(chunks[0].loc[0, "create_date"]) == pd.Timestamp("2026-11-15 12:30:00")


def test_vod_content_is_adapted_to_legacy_clip_family_and_field_names(tmp_path, monkeypatch):
    root = _vnpt_root(tmp_path / "source")
    _write_partition(
        root,
        "vmp_content_vod_info_updated",
        "data_date=20261115",
        [
            "content_id", "content_name", "type_id", "content_status",
            "content_duration", "vod_code", "movie_cate_name", "filename_date",
        ],
        [["00042", "Program", "3", "1", "120", "vod-42", "Drama", "20261115"]],
    )
    monkeypatch.setenv("RECSYS_VNPT_SOURCE_ROOT", str(root))

    snapshots, tombstones, skipped = _content_sources(tmp_path, "all")

    assert not tombstones.any().any()
    assert not skipped
    assert snapshots[0].frame.loc[0, "content_family"] == "clip"
    assert snapshots[0].frame.loc[0, "VOD_CODE"] == "vod-42"
    assert snapshots[0].frame.loc[0, "content_category_name"] == "Drama"
    assert snapshots[0].timestamp == pd.Timestamp("2026-11-15")


def test_tag_content_tag_and_rule_adapters_use_latest_vnpt_partitions(tmp_path, monkeypatch):
    root = _vnpt_root(tmp_path / "source")
    for partition, tag_name, content_id, rule_id in (
        ("data_month=202610", "old", "old-content", "old-rule"),
        ("data_month=202611", "current", "current-content", "current-rule"),
    ):
        _write_partition(
            root, "tag_definitions", partition, ["tag_id", "tag_name"], [["t1", tag_name]]
        )
        _write_partition(
            root, "content_tags", partition, ["content_id", "tag_id"], [[content_id, "t1"]]
        )
        _write_partition(
            root,
            "recommend_rule_full_info",
            partition,
            ["RULE_ID", "LIST_TAGS_ID"],
            [[rule_id, "t1"]],
        )
    monkeypatch.setenv("RECSYS_VNPT_SOURCE_ROOT", str(root))

    tags, content_tags, rules = _load_tags_content_tags_rules(tmp_path, "vnpt")

    assert tags.loc[0, "tag_name"] == "current"
    assert content_tags.loc[0, "content_id"] == "current-content"
    assert rules.loc[0, "RULE_ID"] == "current-rule"
