from __future__ import annotations

import json
import zlib

import pandas as pd
import pytest

from recsys_vnpt.vnpt_converter import (
    ConversionConfig,
    DeflatePartitionWriter,
    convert,
    iter_json_records,
    map_named_record,
    partition_from_timestamp,
    read_template_header,
    safe_output_paths,
)
from recsys_vnpt.vnpt_reader import iter_deflate_rows


def test_template_header_is_used_in_exact_order(tmp_path):
    folder = tmp_path / "template" / "watch_history_v2" / "data_date=20261115"
    folder.mkdir(parents=True)
    (folder / "_header.csv").write_text("content_id|username|duration", encoding="utf-8")

    assert read_template_header(tmp_path / "template", "watch_history_v2") == [
        "content_id", "username", "duration",
    ]


def test_named_mapping_preserves_identifiers_nulls_and_explicit_aliases():
    source = {"CONTENT_ID": "0007", "VOD_CODE": "AVOD", "old_only": "ignored"}

    output, mapping = map_named_record(
        source,
        ["content_id", "vod_code", "content_name"],
        aliases={"VOD_CODE": "vod_code"},
    )

    assert output == {"content_id": "0007", "vod_code": "AVOD", "content_name": None}
    assert mapping == {"CONTENT_ID": "content_id", "VOD_CODE": "vod_code"}


def test_deflate_writer_quotes_pipe_and_writes_success_only_after_finish(tmp_path):
    writer = DeflatePartitionWriter(tmp_path / "out", "watch_history_v2", ["id", "name"], rows_per_file=1)
    writer.write("data_date=20261115", [{"id": "0001", "name": "A | B"}])

    partition = tmp_path / "out" / "watch_history_v2" / "data_date=20261115"
    assert (partition / "_header.csv").read_text(encoding="utf-8").strip() == "id|name"
    assert not (partition / "_SUCCESS").exists()
    data_file = next(partition.glob("*.deflate"))
    assert list(iter_deflate_rows(data_file)) == [["0001", "A | B"]]

    writer.finish()

    assert (partition / "_SUCCESS").is_file()


def test_deflate_writer_serializes_null_as_vnpt_null_marker(tmp_path):
    writer = DeflatePartitionWriter(tmp_path / "out", "tag_definitions", ["tag_id", "tag_name"])
    writer.write("data_date=20261115", [{"tag_id": "0002", "tag_name": None}])
    writer.finish()
    data_file = next((tmp_path / "out/tag_definitions/data_date=20261115").glob("*.deflate"))

    assert list(iter_deflate_rows(data_file)) == [["0002", None]]


def test_json_array_reader_streams_objects_and_skips_non_records(tmp_path):
    path = tmp_path / "records.json"
    path.write_text(json.dumps([{"id": "0001"}, None, {"id": "0002"}]), encoding="utf-8")

    assert list(iter_json_records(path, chunk_size=2)) == [[{"id": "0001"}, {"id": "0002"}]]


def test_partition_from_source_timestamp_never_uses_current_date():
    assert partition_from_timestamp("2025-03-10 09:08:07", monthly=False) == "data_date=20250310"
    assert partition_from_timestamp("202503", monthly=True) == "data_month=202503"
    with pytest.raises(ValueError, match="timestamp"):
        partition_from_timestamp(None, monthly=False)


def test_output_cannot_overlap_source_or_template(tmp_path):
    source = tmp_path / "data" / "data"
    template = tmp_path / "data" / "data_new"
    output = tmp_path / "data" / "data_new_test"
    source.mkdir(parents=True)
    template.mkdir(parents=True)

    assert safe_output_paths(source, template, output)[2] == output.resolve()
    with pytest.raises(ValueError, match="overlap"):
        safe_output_paths(source, template, source / "converted")


def test_conversion_streams_sources_publishes_and_reports_round_trip(tmp_path):
    pytest.importorskip("pyarrow")
    source = tmp_path / "data" / "data"
    template = tmp_path / "data" / "data_new"
    output = tmp_path / "data" / "data_new_test"
    report_path = tmp_path / "reports" / "conversion.json"
    tables = {
        "watch_history_v2": ["profile_id", "username", "content_id", "duration", "create_date", "content_name"],
        "it_customer_info": ["username", "province", "tentinh", "sex", "birthday", "package_code"],
        "vmp_content_movie_info_updated": ["content_id", "content_name", "type_id", "content_status", "content_duration", "create_date", "vod_code", "movie_cate_name", "filename_date"],
        "vmp_content_music_info_updated": ["content_id", "content_name", "type_id", "content_status", "content_duration", "create_date", "vod_code", "filename_date"],
        "vmp_content_vod_info_updated": ["content_id", "content_name", "type_id", "content_status", "content_duration", "create_date", "vod_code", "filename_date"],
        "tag_definitions": ["tag_id", "tag_name", "status", "tag_type", "tag_cate", "created_date", "updated_date", "partition_date"],
        "content_tags": ["content_id", "content_type", "id", "tag_id", "partition_date"],
    }
    for table, columns in tables.items():
        folder = template / table / "data_date=20250311"
        folder.mkdir(parents=True)
        (folder / "_header.csv").write_text("|".join(columns), encoding="utf-8")
    rule_template = template / "recommend_rule_full_info/data_date=20250311"
    rule_template.mkdir(parents=True)
    pd.DataFrame({"RULE_ID": ["1"], "LIST_TAGS_ID": ["2,3"]}).to_parquet(rule_template / "rules.parquet")

    duration_dir = source / "duration"
    duration_dir.mkdir(parents=True)
    pd.DataFrame([{"profile_id": "0007", "username": "user", "content_id": "0008", "duration": "60", "create_date": "2025-03-10 09:08:07", "content_name": "Title | One"}]).to_csv(duration_dir / "duration1.csv", index=False)
    source.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"username": "user", "province": "01", "tentinh": "Hanoi", "sex": "1", "birthday": "19900101", "package_code": "P1", "time_month": "202503"}]).to_parquet(source / "month_mytv_info.parquet")
    (source / "mytv_vmp_content/20250310").mkdir(parents=True)
    content_rows = {
        "content_movie_20250310_000001.json": {"content_id": "0001", "content_name": "Movie", "type_id": "2", "content_status": "1", "content_duration": "600", "createdate": "2025-03-10 08:00:00", "VOD_CODE": "AVOD", "content_category_name": "Drama"},
        "music_video_20250310_000002.json": {"content_id": "0002", "content_name": "Music", "type_id": "3", "content_status": "1", "content_duration": "180", "createdate": "2025-03-10 08:00:00", "VOD_CODE": "SVOD"},
        "content_clip_20250310_000003.json": {"content_id": "0003", "content_name": "Clip", "type_id": "6", "content_status": "1", "content_duration": "90", "createdate": "2025-03-10 08:00:00", "VOD_CODE": "AVOD"},
    }
    for name, row in content_rows.items():
        (source / "mytv_vmp_content/20250310" / name).write_text(json.dumps([row]), encoding="utf-8")
    (source / "tags/20250311").mkdir(parents=True)
    (source / "tags/20250311/TAG.json").write_text(json.dumps([{"TAG_ID": "0002", "TAG_NAME": "Drama", "STATUS": "1", "TAG_TYPE": "1"}]), encoding="utf-8")
    (source / "content_tags/20250311").mkdir(parents=True)
    (source / "content_tags/20250311/CONTENT_TO_TAG.json").write_text(json.dumps([{"ID": "1", "TAG_ID": "0002", "CONTENT_ID": "0001", "CONTENT_TYPE": "2"}]), encoding="utf-8")
    pd.DataFrame({"RULE_ID": ["0001"], "LIST_TAGS_ID": ["0002"], "rule_name": ["R"]}).to_parquet(source / "rule_info.parquet")

    report = convert(ConversionConfig(
        source_root=source,
        template_root=template,
        output_root=output,
        report_path=report_path,
        snapshot_date="20250311",
        chunk_size=1,
        rows_per_file=1,
    ))

    assert report.status == "complete"
    assert report.tables["watch_history_v2"].converted_rows == 1
    assert report.tables["vmp_content_vod_info_updated"].converted_rows == 1
    assert (output / "watch_history_v2/data_date=20250310/_SUCCESS").is_file()
    assert report_path.is_file()


def test_existing_output_requires_explicit_overwrite(tmp_path):
    source = tmp_path / "data" / "data"
    template = tmp_path / "data" / "data_new"
    output = tmp_path / "data" / "data_new_test"
    source.mkdir(parents=True)
    template.mkdir()
    output.mkdir()

    with pytest.raises(FileExistsError, match="--overwrite"):
        convert(ConversionConfig(source, template, output, tmp_path / "report.json"))
