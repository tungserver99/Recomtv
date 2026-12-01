from __future__ import annotations

import json
import zlib

import pandas as pd
import pytest

from recsys_vnpt.vnpt_reader import (
    TableStats,
    canonicalize_tag_data,
    inspect_screen_behavior,
    iter_deflate_rows,
    read_content_info,
    read_customer_info,
    read_rules,
    read_tags,
    read_watch_history,
    write_report,
)


WATCH_COLUMNS = [
    "content_id", "content_name", "content_type", "create_date", "device_id",
    "device_type", "domain_api", "drm", "duration", "ip_client", "member_id",
    "os_version", "partition", "product_id", "product_plugin_id", "provider_id",
    "recommendation", "sub_content_name", "sub_content_starttime", "user_type",
    "username", "version_number", "is_ads", "device_model", "version_name",
    "is_preview", "request_id", "title", "profile_id", "keyword", "old_screen",
    "profile_type", "product_plugin", "is_user_eco", "device_name", "uuid",
    "date_time", "row_idx", "col_idx", "area_code", "partition_",
    "interactive_platform", "phien_ban_app", "manufacturer_id", "album_id",
    "refer_path", "log_datetime", "is_tv", "campaign_id", "campaign_info",
    "campaign_keyword", "additional_id", "additional_type", "refer_screen",
    "parent_click_session_id", "click_session_id", "play_session_id", "platform",
    "filename_date",
]


def _write_deflate_partition(root, table, partition, columns, filenames_and_rows):
    folder = root / table / partition
    folder.mkdir(parents=True)
    (folder / "_header.csv").write_text("|".join(columns), encoding="utf-8")
    for filename, rows in filenames_and_rows:
        payload = "".join("|".join(row) + "\n" for row in rows)
        (folder / filename).write_bytes(zlib.compress(payload.encode("utf-8")))
    return folder


def _watch_row(**overrides):
    values = {
        "content_id": "000042", "content_name": "Program", "content_type": "2",
        "create_date": "2026-11-15 12:34:56", "duration": "123.5",
        "member_id": "000009", "recommendation": "rec-1", "sub_content_name": "Episode",
        "username": "user-1", "request_id": "req-1", "profile_id": "000007",
        "uuid": "uuid-1", "date_time": "2026-11-15 12:34:55", "refer_path": "/home",
        "filename_date": "20261115",
    }
    values.update(overrides)
    return [values.get(column, "") for column in WATCH_COLUMNS]


def test_watch_history_recovers_pipe_in_content_name_and_keeps_ids_as_strings(tmp_path):
    assert len(WATCH_COLUMNS) == 59
    row = _watch_row(content_name="Program | International", duration="45")
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261115", WATCH_COLUMNS,
                            [("part-a.deflate", [row])])
    stats = TableStats("watch_history_v2")

    chunks = list(read_watch_history(tmp_path, chunk_size=1, stats=stats))

    assert len(chunks) == 1
    record = chunks[0].iloc[0]
    assert record["content_name"] == "Program | International"
    assert record["content_id"] == "000042"
    assert record["profile_id"] == "000007"
    assert record["member_id"] == "000009"
    assert record["username"] == "user-1"
    assert record["request_id"] == "req-1"
    assert record["recommendation"] == "rec-1"
    assert record["refer_path"] == "/home"
    assert record["filename_date"] == "20261115"
    assert record["date_time"] == pd.Timestamp("2026-11-15 12:34:55")
    assert record["duration"] == 45
    assert record["create_date"] == pd.Timestamp("2026-11-15 12:34:56")
    assert stats.rows_recovered == 1


@pytest.mark.parametrize("field", ["content_name", "sub_content_name"])
def test_watch_history_recovers_pipe_in_either_name_field(tmp_path, field):
    row = _watch_row(**{field: "First | Second"})
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_month=202611", WATCH_COLUMNS,
                            [("renamed.deflate", [row])])

    record = next(read_watch_history(tmp_path)).iloc[0]

    assert record[field] == "First | Second"
    assert record["profile_id"] == "000007"


def test_watch_history_recovers_pipes_in_both_name_fields_across_files(tmp_path):
    row = _watch_row(content_name="Title | Live", sub_content_name="Part 1 | Extra")
    other = _watch_row(content_id="000043")
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261115", WATCH_COLUMNS,
                            [("one.deflate", [row]), ("another-name.deflate", [other])])

    records = pd.concat(list(read_watch_history(tmp_path)), ignore_index=True)

    by_id = records.set_index("content_id")
    assert by_id.loc["000042", "content_name"] == "Title | Live"
    assert by_id.loc["000042", "sub_content_name"] == "Part 1 | Extra"
    assert by_id.loc["000043", "content_name"] == "Program"


def test_watch_history_quarantines_unreadable_row_without_logging_values(tmp_path):
    row = _watch_row(duration="not-a-number")
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261115", WATCH_COLUMNS,
                            [("data.deflate", [row])])
    stats = TableStats("watch_history_v2")

    chunks = list(read_watch_history(tmp_path, stats=stats))

    assert chunks == []
    assert stats.rows_invalid == 1
    assert stats.issues[0]["reason"] == "invalid_duration"
    assert "000042" not in json.dumps(stats.to_dict())


def test_watch_history_rejects_multiple_valid_alignments_with_different_fields(tmp_path):
    row = _watch_row(
        content_name="Title | 2026-10-01",
        content_type="2026-11-15",
        drm="123",
    )
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261115", WATCH_COLUMNS,
                            [("ambiguous.deflate", [row])])
    stats = TableStats("watch_history_v2")

    assert list(read_watch_history(tmp_path, stats=stats)) == []

    assert stats.rows_invalid == 1
    assert stats.rows_recovered == 0
    assert stats.issues[0]["reason"] == "ambiguous_alignment"


def test_deflate_iterator_reports_physical_row_and_converts_null_marker(tmp_path):
    _write_deflate_partition(tmp_path, "sample", "data_date=20261115", ["id", "name"],
                            [("a.deflate", [["0001", r"\N"], ["0002", ""]])])
    path = tmp_path / "sample/data_date=20261115/a.deflate"

    rows = list(iter_deflate_rows(path))

    assert rows == [["0001", None], ["0002", ""]]


def test_watch_history_counts_invalid_create_date_and_nan_duration(tmp_path):
    bad_date = _watch_row(create_date="not-a-date")
    bad_duration = _watch_row(content_id="000043", duration="NaN")
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261115", WATCH_COLUMNS,
                            [("part.deflate", [bad_date, bad_duration])])
    stats = TableStats("watch_history_v2")

    assert list(read_watch_history(tmp_path, stats=stats)) == []
    assert stats.rows_invalid == 2
    assert {issue["reason"] for issue in stats.issues} == {"invalid_create_date", "invalid_duration"}


def test_watch_history_reads_new_partition_and_file_names(tmp_path):
    row_one = _watch_row(content_id="000001")
    row_two = _watch_row(content_id="000002")
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261115", WATCH_COLUMNS,
                            [("first.deflate", [row_one])])
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261116", WATCH_COLUMNS,
                            [("renamed-part.deflate", [row_two])])

    rows = pd.concat(list(read_watch_history(tmp_path)), ignore_index=True)

    assert set(rows["content_id"]) == {"000001", "000002"}
    assert set(rows["source_partition"]) == {"data_date=20261115", "data_date=20261116"}


def test_watch_history_uses_each_partition_header_order(tmp_path):
    columns = ["username", "content_name", "content_type", "create_date", "duration",
               "content_id", "profile_id", "sub_content_name"]
    row = ["user", "Title", "2", "2026-11-15 10:00:00", "31", "0008", "0009", "Episode"]
    _write_deflate_partition(tmp_path, "watch_history_v2", "data_date=20261117", columns,
                            [("different-schema.deflate", [row])])

    record = next(read_watch_history(tmp_path)).iloc[0]

    assert record["username"] == "user"
    assert record["content_id"] == "0008"
    assert record["profile_id"] == "0009"
    assert record["duration"] == 31


def test_regular_reader_rejects_wrong_field_count_and_continues(tmp_path):
    columns = ["tag_id", "tag_name", "status"]
    _write_deflate_partition(tmp_path, "tag_definitions", "data_date=20261115", columns,
                            [("tags.deflate", [["01", "Good", "1", "extra"], ["02", "Other", "0"]])])
    stats = TableStats("tag_definitions")

    chunks = list(read_tags(tmp_path, stats=stats))

    assert sum(len(frame) for frame in chunks) == 1
    assert (stats.rows_total, stats.rows_valid, stats.rows_invalid) == (2, 1, 1)
    assert stats.issues[0]["reason"] == "field_count_mismatch"


def test_screen_behavior_reports_width_mismatch_without_repair_or_values(tmp_path):
    stats = TableStats("screen_behavior")
    _write_deflate_partition(tmp_path, "screen_behavior", "data_date=20261115", ["profile_id", "action"],
                            [("screen.deflate", [["0001", "open", "extra"], ["0002", "click"]])])

    assert list(inspect_screen_behavior(tmp_path, stats)) == []
    assert (stats.rows_valid, stats.rows_invalid, stats.rows_total) == (1, 1, 2)
    assert stats.issues[0]["reason"] == "field_count_mismatch"
    assert "0001" not in json.dumps(stats.to_dict())


def test_existing_tag_canonicalizer_applies_active_tag_filter():
    tags = pd.DataFrame({"tag_id": ["01", "02"], "tag_name": ["active", "inactive"], "status": ["1", "0"]})
    content_tags = pd.DataFrame({"content_id": ["0001", "0001"], "tag_id": ["01", "02"]})

    result = canonicalize_tag_data(content_tags, tags)

    assert result[["content_id", "tag_id", "tag_name"]].to_dict("records") == [
        {"content_id": "0001", "tag_id": "01", "tag_name": "active"},
    ]


def test_customer_info_maps_required_normalizer_columns_across_month_partitions(tmp_path):
    columns = ["username", "province", "tentinh", "sex", "birthday", "package_code", "other"]
    _write_deflate_partition(tmp_path, "it_customer_info", "data_month=202611", columns,
                            [("part.deflate", [["USER", "01", "Hanoi", "1", "19900101", "PKG", "x"]])])

    chunks = list(read_customer_info(tmp_path))

    assert set(columns[:6]) <= set(chunks[0].columns)
    assert chunks[0].loc[0, "username"] == "USER"
    assert chunks[0].loc[0, "province"] == "01"


def test_content_info_preserves_source_family_and_does_not_guess_vod_mapping(tmp_path):
    columns = ["content_id", "content_name", "type_id", "content_status", "content_duration",
               "create_date", "modifydate", "content_category"]
    for table, family in (("vmp_content_movie_info_updated", "movie"),
                          ("vmp_content_music_info_updated", "music"),
                          ("vmp_content_vod_info_updated", "vod")):
        _write_deflate_partition(tmp_path, table, "data_date=20261115", columns,
                                [("new-filename.deflate", [["001", "Title", "2", "1", "3600",
                                                              "2026-11-15", "2026-11-16", "Drama"]])])
    chunks = list(read_content_info(tmp_path))

    assert {frame.iloc[0]["source_family"] for frame in chunks} == {"movie", "music", "vod"}
    vod = next(frame for frame in chunks if frame.iloc[0]["source_family"] == "vod")
    assert pd.isna(vod.iloc[0]["content_family"])
    assert vod.iloc[0]["content_id"] == "001"
    assert vod.iloc[0]["content_duration"] == 3600
    assert vod.iloc[0]["create_date"] == pd.Timestamp("2026-11-15")


def test_customer_info_maps_legacy_column_aliases(tmp_path):
    columns = ["user_name", "province_code", "province_name", "gender", "birth_date", "product_code"]
    _write_deflate_partition(tmp_path, "it_customer_info", "data_month=202611", columns,
                            [("members.deflate", [["USER", "01", "Hanoi", "1", "19900101", "PKG"]])])

    record = next(read_customer_info(tmp_path)).iloc[0]

    assert record["username"] == "USER"
    assert record["province"] == "01"
    assert record["tentinh"] == "Hanoi"
    assert record["sex"] == "1"
    assert record["birthday"] == "19900101"
    assert record["package_code"] == "PKG"


def test_rules_reader_keeps_membership_fields_and_report_omits_values(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "recommend_rule_full_info/data_date=20261115/rules.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"RULE_ID": ["0001"], "LIST_TAGS_ID": ["01,02"], "rule_name": ["private"]}).to_parquet(path)
    stats = TableStats("recommend_rule_full_info")

    chunks = list(read_rules(tmp_path, stats=stats))
    report_path = tmp_path / "report.json"
    write_report(tmp_path, report_path, [stats])

    assert chunks[0][["RULE_ID", "LIST_TAGS_ID"]].iloc[0].tolist() == ["0001", "01,02"]
    assert "private" not in report_path.read_text(encoding="utf-8")

