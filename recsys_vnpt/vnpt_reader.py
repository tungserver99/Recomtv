"""Streaming readers for VNPT's extracted ``data/data_new`` delivery.

The readers in this module are intentionally independent from the legacy
Prepare Data source readers. They preserve source partitions and filenames,
stream compressed rows in bounded chunks, and never write record values to the
diagnostics report.
"""
from __future__ import annotations

import argparse
import codecs
import csv
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Iterable, Iterator, Sequence
import zlib

import numpy as np
import pandas as pd

from recsys_vnpt.canonical import canonicalize_content_tags
from recsys_vnpt.data_sources import REQUIRED_USER_COLUMNS, USER_COLUMN_ALIASES


TABLES = (
    "watch_history_v2",
    "it_customer_info",
    "vmp_content_movie_info_updated",
    "vmp_content_music_info_updated",
    "vmp_content_vod_info_updated",
    "tag_definitions",
    "content_tags",
    "recommend_rule_full_info",
    "screen_behavior",
)
CONTENT_TABLES = {
    "vmp_content_movie_info_updated": "movie",
    "vmp_content_music_info_updated": "music",
    "vmp_content_vod_info_updated": "vod",
}
WATCH_REQUIRED = ("profile_id", "username", "content_id", "duration", "create_date")
WATCH_OPTIONAL = (
    "member_id", "filename_date", "uuid", "request_id", "recommendation",
    "refer_path", "date_time",
)
PREPARE_WATCH_COLUMNS = (
    "profile_id", "username", "content_id", "duration", "create_date",
    "member_id", "filename_date", "uuid", "request_id", "recommendation",
    "refer_path", "date_time",
)
WATCH_NAME_FIELDS = ("content_name", "sub_content_name")
CONTENT_FIELDS = (
    "content_id", "content_name", "content_name_en", "content_desc", "content_desc_en",
    "content_country", "cate_id_list", "content_category", "content_single",
    "content_publish_year", "content_director", "content_actor", "content_duration",
    "content_quality", "content_status", "type_id", "create_date", "publish_date",
    "modifydate", "locked_level", "contract", "vod_code", "reason_disable",
    "movie_cate_name", "origin_type", "filename_date",
)
CUSTOMER_FIELDS = tuple(REQUIRED_USER_COLUMNS)
TAG_FIELDS = ("tag_id", "tag_name", "status", "tag_type", "tag_cate", "created_date", "updated_date")
CONTENT_TAG_FIELDS = ("content_id", "tag_id", "content_type", "partition_date")
RULE_REQUIRED = ("RULE_ID", "LIST_TAGS_ID")


@dataclass
class TableStats:
    """Counts and schema metadata for one table; issue entries contain no values."""

    table: str
    source_files: list[str] = field(default_factory=list)
    schemas: dict[str, list[str]] = field(default_factory=dict)
    column_types: dict[str, str] = field(default_factory=dict)
    mapped_fields: list[str] = field(default_factory=list)
    rows_total: int = 0
    rows_valid: int = 0
    rows_invalid: int = 0
    rows_recovered: int = 0
    issues: list[dict[str, object]] = field(default_factory=list)

    def add_issue(self, source: str, row: int | None, reason: str) -> None:
        # Keep a bounded, value-free sample so a bad delivery cannot create a
        # huge report or leak usernames/content fields.
        if len(self.issues) < 500:
            issue: dict[str, object] = {"source": source, "reason": reason}
            if row is not None:
                issue["row"] = row
            self.issues.append(issue)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def _read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="|", quotechar='"'))
    if len(rows) != 1 or not rows[0]:
        raise ValueError(f"Invalid _header.csv: {path}")
    columns = [name.strip() for name in rows[0]]
    if any(not name for name in columns) or len(set(columns)) != len(columns):
        raise ValueError(f"Header has blank or duplicate column names: {path}")
    return columns


def _iter_utf8_lines(path: Path, block_size: int = 256 * 1024) -> Iterator[str]:
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    decompressor = zlib.decompressobj()
    pending = ""
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            parts = (pending + decoder.decode(decompressor.decompress(block))).split("\n")
            pending = parts.pop()
            for line in parts:
                yield line.rstrip("\r")
        parts = (pending + decoder.decode(decompressor.flush(), final=True)).split("\n")
        pending = parts.pop()
        for line in parts:
            yield line.rstrip("\r")
    if not decompressor.eof:
        raise ValueError(f"Incomplete zlib stream: {path.name}")
    if pending:
        yield pending.rstrip("\r")


def iter_deflate_rows(path: str | Path) -> Iterator[list[str | None]]:
    """Yield pipe-delimited rows from a zlib UTF-8 file; ``\\N`` becomes None."""
    source = Path(path)
    for row in csv.reader(_iter_utf8_lines(source), delimiter="|", quotechar='"'):
        yield [None if value == r"\N" else value for value in row]


def _data_files(root: Path, table: str) -> list[Path]:
    folder = root / table
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".deflate", ".parquet"}
    )


def _source_metadata(path: Path, root: Path) -> tuple[str, str]:
    relative = _relative(path, root)
    partition = next(
        (part for part in path.parts if re.fullmatch(r"data_(?:date=\d{8}|month=\d{6})", part)),
        "",
    )
    return relative, partition


def _record_schema(stats: TableStats, source: str, columns: Sequence[str]) -> None:
    stats.schemas[source] = list(columns)
    stats.source_files.append(source)


def _raw_rows(path: Path, root: Path, stats: TableStats) -> Iterator[tuple[list[str | None], list[str], str, str, int]]:
    source = _relative(path, root)
    header_path = path.parent / "_header.csv"
    if not header_path.is_file():
        stats.add_issue(source, None, "missing_partition_header")
        return
    try:
        columns = _read_header(header_path)
    except (OSError, ValueError, csv.Error, UnicodeError):
        stats.add_issue(source, None, "invalid_partition_header")
        return
    _record_schema(stats, source, columns)
    source_file, partition = _source_metadata(path, root)
    try:
        for index, values in enumerate(iter_deflate_rows(path), start=1):
            stats.rows_total += 1
            yield values, columns, source_file, partition, index
    except (OSError, ValueError, UnicodeError, csv.Error, zlib.error):
        stats.add_issue(source, None, "deflate_read_error")


def _string(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _watch_candidate(values: Sequence[str | None], columns: Sequence[str], extra_name_tokens: dict[str, int]) -> dict[str, object] | None:
    if len(values) < len(columns):
        return None
    mapped: dict[str, object] = {}
    cursor = 0
    try:
        for column in columns:
            take = 1 + extra_name_tokens.get(column, 0)
            if column in WATCH_NAME_FIELDS:
                name_parts = values[cursor:cursor + take]
                mapped[column] = None if all(item is None for item in name_parts) else "|".join("" if item is None else item for item in name_parts)
            else:
                mapped[column] = values[cursor]
            cursor += take
    except IndexError:
        return None
    if cursor != len(values):
        return None
    if not all(column in mapped and _string(mapped[column]) is not None for column in WATCH_REQUIRED):
        return None
    if "content_type" in mapped and _string(mapped["content_type"]) is None:
        return None
    try:
        duration = float(str(mapped["duration"]).strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(duration):
        return None
    create_date = pd.to_datetime(mapped["create_date"], errors="coerce")
    if pd.isna(create_date):
        return None
    mapped["duration"] = duration
    mapped["create_date"] = create_date
    if "date_time" in mapped:
        mapped["date_time"] = pd.to_datetime(mapped["date_time"], errors="coerce")
        raw_date_time = values[columns.index("date_time")]
        if _string(raw_date_time) is not None and pd.isna(mapped["date_time"]):
            return None
    if "filename_date" in mapped:
        filename_date = _string(mapped["filename_date"])
        if filename_date is not None and not re.fullmatch(r"\d{8}", filename_date):
            return None
    for field_name in ("content_id", "profile_id", "member_id", "request_id", "uuid"):
        if field_name in mapped:
            mapped[field_name] = _string(mapped[field_name])
    if "username" in mapped:
        mapped["username"] = _string(mapped["username"])
    for field_name in WATCH_NAME_FIELDS:
        if field_name in mapped:
            mapped[field_name] = _string(mapped[field_name])
    return mapped


def _watch_signature(record: dict[str, object], columns: Sequence[str]) -> tuple[object, ...]:
    signature_names = (*WATCH_REQUIRED, "content_type", *(name for name in WATCH_OPTIONAL if name in columns))
    return tuple(record.get(name) for name in signature_names)


def _watch_candidates(values: Sequence[str | None], columns: Sequence[str]) -> list[dict[str, object]]:
    name_fields = [name for name in WATCH_NAME_FIELDS if name in columns]
    extra = len(values) - len(columns)
    if extra < 0 or (extra and not name_fields):
        return []
    candidates: dict[tuple[object, ...], dict[str, object]] = {}
    distributions = [()] if extra == 0 else _distributions(extra, len(name_fields))
    for allocation in distributions:
        record = _watch_candidate(values, columns, dict(zip(name_fields, allocation)))
        if record is not None:
            candidates.setdefault(_watch_signature(record, columns), record)
    return list(candidates.values())


def _distributions(total: int, slots: int) -> Iterator[tuple[int, ...]]:
    if slots == 1:
        yield (total,)
    elif slots == 2:
        for first in range(total + 1):
            yield (first, total - first)


def _to_frame(records: list[dict[str, object]], source_files: list[str], partitions: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records)
    frame["source_file"] = source_files
    frame["source_partition"] = partitions
    return frame


def _fast_watch_record(values: Sequence[str | None], columns: Sequence[str], index: dict[str, int]) -> dict[str, object] | None:
    """Select duration-reader values only; date/number parsing is batch vectorized."""
    if len(values) != len(columns):
        return None
    for name in WATCH_REQUIRED:
        if name not in index or _string(values[index[name]]) is None:
            return None
    if "content_type" in index and _string(values[index["content_type"]]) is None:
        return None
    result = {
        name: values[index[name]]
        for name in (*WATCH_REQUIRED, *WATCH_OPTIONAL)
        if name in index
    }
    filename_date = _string(result.get("filename_date"))
    if filename_date is not None and not re.fullmatch(r"\d{8}", filename_date):
        return None
    for name in ("profile_id", "content_id", "member_id", "request_id", "uuid", "username",
                 "recommendation", "refer_path", "filename_date"):
        if name in result:
            result[name] = _string(result[name])
    return result


def _convert_watch_batch(
    records: list[dict[str, object]], sources: list[str], partitions: list[str],
    row_numbers: list[int], report: TableStats,
) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(records)
    duration = pd.to_numeric(frame["duration"], errors="coerce")
    create_date = pd.to_datetime(frame["create_date"], errors="coerce")
    raw_date_time = frame.get("date_time", pd.Series(pd.NA, index=frame.index))
    date_time = pd.to_datetime(raw_date_time, errors="coerce")
    valid_duration = duration.notna() & np.isfinite(duration.to_numpy(dtype=float, na_value=np.nan))
    valid_create = create_date.notna()
    has_date_time = raw_date_time.map(lambda value: _string(value) is not None)
    valid_date_time = ~has_date_time | date_time.notna()
    valid = valid_duration & valid_create & valid_date_time
    for pos, is_valid in enumerate(valid.tolist()):
        if is_valid:
            continue
        reason = "invalid_duration" if not valid_duration.iloc[pos] else "invalid_create_date" if not valid_create.iloc[pos] else "unsafe_alignment_or_invalid_required_field"
        report.rows_invalid += 1
        report.add_issue(sources[pos], row_numbers[pos], reason)
    frame = frame.loc[valid].copy()
    frame["duration"] = duration.loc[valid].astype(float)
    frame["create_date"] = create_date.loc[valid]
    frame["date_time"] = date_time.loc[valid]
    for name in WATCH_OPTIONAL:
        if name not in frame:
            frame[name] = pd.NaT if name == "date_time" else pd.NA
    frame["source_file"] = [source for source, keep in zip(sources, valid.tolist()) if keep]
    frame["source_partition"] = [partition for partition, keep in zip(partitions, valid.tolist()) if keep]
    report.rows_valid += len(frame)
    return frame


def read_watch_history(
    root: str | Path,
    chunk_size: int = 100_000,
    stats: TableStats | None = None,
    projection: Sequence[str] | None = None,
    files: Sequence[str | Path] | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream safe, validated `watch_history_v2` chunks in Recomtv's duration schema."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    base = Path(root)
    report = stats if stats is not None else TableStats("watch_history_v2")
    report.mapped_fields = list(WATCH_REQUIRED) + [name for name in WATCH_OPTIONAL]
    pending: list[dict[str, object]] = []
    sources: list[str] = []
    partitions: list[str] = []
    fast_records: list[dict[str, object]] = []
    fast_sources: list[str] = []
    fast_partitions: list[str] = []
    fast_row_numbers: list[int] = []
    source_files = sorted(Path(item) for item in files) if files is not None else _data_files(base, "watch_history_v2")
    if not source_files:
        report.add_issue("watch_history_v2", None, "no_data_files")
    for path in source_files:
        column_index: dict[str, int] | None = None
        for values, columns, source, partition, row_number in _raw_rows(path, base, report):
            if column_index is None:
                column_index = {name: idx for idx, name in enumerate(columns)}
            missing = [name for name in WATCH_REQUIRED if name not in columns]
            if missing:
                report.rows_invalid += 1
                report.add_issue(source, row_number, "missing_required_columns")
                continue
            if projection is not None and len(values) == len(columns):
                fast = _fast_watch_record(values, columns, column_index)
                if fast is not None:
                    if pending:
                        frame = _to_frame(pending, sources, partitions)
                        if projection is not None:
                            selected = [name for name in projection if name in frame]
                            frame = frame[selected + [name for name in ("source_file", "source_partition") if name not in selected]]
                        yield frame
                        pending, sources, partitions = [], [], []
                    fast_records.append(fast)
                    fast_sources.append(source)
                    fast_partitions.append(partition)
                    fast_row_numbers.append(row_number)
                    if len(fast_records) >= chunk_size:
                        frame = _convert_watch_batch(fast_records, fast_sources, fast_partitions, fast_row_numbers, report)
                        if projection is not None:
                            selected = [name for name in projection if name in frame]
                            frame = frame[selected + [name for name in ("source_file", "source_partition") if name not in selected]]
                        if not frame.empty:
                            yield frame
                        fast_records, fast_sources, fast_partitions, fast_row_numbers = [], [], [], []
                    continue
            if fast_records:
                frame = _convert_watch_batch(fast_records, fast_sources, fast_partitions, fast_row_numbers, report)
                if projection is not None:
                    selected = [name for name in projection if name in frame]
                    frame = frame[selected + [name for name in ("source_file", "source_partition") if name not in selected]]
                if not frame.empty:
                    yield frame
                fast_records, fast_sources, fast_partitions, fast_row_numbers = [], [], [], []
            candidates = _watch_candidates(values, columns)
            if not candidates:
                report.rows_invalid += 1
                reason = "unsafe_alignment_or_invalid_required_field"
                if len(values) == len(columns):
                    raw_duration = values[columns.index("duration")]
                    try:
                        duration_ok = math.isfinite(float(str(raw_duration).strip()))
                    except (TypeError, ValueError, OverflowError):
                        duration_ok = False
                    if not duration_ok:
                        reason = "invalid_duration"
                    elif pd.isna(pd.to_datetime(values[columns.index("create_date")], errors="coerce")):
                        reason = "invalid_create_date"
                    elif not all(_string(values[columns.index(name)]) for name in ("profile_id", "content_id", "username")):
                        reason = "missing_required_value"
                report.add_issue(source, row_number, reason)
                continue
            # Candidate signatures include every required field, content_type,
            # and each optional field used by the current duration pipeline.
            signatures = {_watch_signature(candidate, columns) for candidate in candidates}
            if len(signatures) != 1:
                report.rows_invalid += 1
                report.add_issue(source, row_number, "ambiguous_alignment")
                continue
            chosen = candidates[0]
            if len(values) != len(columns):
                report.rows_recovered += 1
            for name in WATCH_OPTIONAL:
                chosen.setdefault(name, pd.NaT if name in {"date_time"} else pd.NA)
            pending.append(chosen)
            sources.append(source)
            partitions.append(partition)
            report.rows_valid += 1
            if len(pending) >= chunk_size:
                frame = _to_frame(pending, sources, partitions)
                if projection is not None:
                    selected = [name for name in projection if name in frame]
                    frame = frame[selected + [name for name in ("source_file", "source_partition") if name not in selected]]
                yield frame
                pending, sources, partitions = [], [], []
    if pending:
        frame = _to_frame(pending, sources, partitions)
        if projection is not None:
            selected = [name for name in projection if name in frame]
            frame = frame[selected + [name for name in ("source_file", "source_partition") if name not in selected]]
        if not frame.empty:
            yield frame
    if fast_records:
        frame = _convert_watch_batch(fast_records, fast_sources, fast_partitions, fast_row_numbers, report)
        if projection is not None:
            selected = [name for name in projection if name in frame]
            frame = frame[selected + [name for name in ("source_file", "source_partition") if name not in selected]]
        if not frame.empty:
            yield frame
    for field_name in WATCH_REQUIRED + WATCH_OPTIONAL:
        report.column_types[field_name] = "float" if field_name == "duration" else "datetime64[ns]" if field_name in {"create_date", "date_time"} else "string"


def _iter_parquet_rows(path: Path, root: Path, stats: TableStats, columns: Sequence[str] | None = None, batch_size: int = 100_000) -> Iterator[tuple[pd.DataFrame, str, str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet input requires pyarrow") from exc
    source = _relative(path, root)
    parquet = pq.ParquetFile(path)
    schema_names = list(parquet.schema_arrow.names)
    selected = list(columns) if columns is not None else schema_names
    _record_schema(stats, source, schema_names)
    missing = sorted(set(selected) - set(schema_names))
    if missing:
        stats.add_issue(source, None, "missing_required_columns")
        return
    source_file, partition = _source_metadata(path, root)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=selected):
        frame = batch.to_pandas()
        stats.rows_total += len(frame)
        stats.rows_valid += len(frame)
        yield frame, source_file, partition


def _type_table_frame(table: str, frame: pd.DataFrame, stats: TableStats) -> pd.DataFrame:
    type_group = "content_info" if table == "content_info" or table in CONTENT_TABLES else table
    numeric = {
        "content_info": ("content_duration", "content_publish_year"),
    }.get(type_group, ())
    timestamps = {
        "content_info": ("create_date", "publish_date", "modifydate"),
        "tag_definitions": ("created_date", "updated_date"),
    }.get(type_group, ())
    malformed = 0
    for column in numeric:
        if column not in frame:
            continue
        raw = frame[column]
        converted = pd.to_numeric(raw, errors="coerce")
        has_value = raw.notna() & raw.astype("string").str.strip().ne("")
        malformed += int((has_value & converted.isna()).sum())
        frame[column] = converted
    for column in timestamps:
        if column not in frame:
            continue
        raw = frame[column]
        converted = pd.to_datetime(raw, errors="coerce")
        has_value = raw.notna() & raw.astype("string").str.strip().ne("")
        malformed += int((has_value & converted.isna()).sum())
        frame[column] = converted
    if malformed:
        stats.rows_invalid += malformed
        stats.rows_valid = max(0, stats.rows_valid - malformed)
        stats.add_issue(stats.table, None, "invalid_mapped_type_value")
    stats.column_types.update({
        str(column): str(dtype)
        for column, dtype in frame.dtypes.items()
        if column not in {"source_file", "source_partition"}
    })
    return frame


def _iter_simple_table(
    root: Path,
    table: str,
    fields: Sequence[str] | None,
    chunk_size: int,
    stats: TableStats,
    required_fields: Sequence[str] | None = None,
    files: Sequence[str | Path] | None = None,
) -> Iterator[pd.DataFrame]:
    """Stream a regular table, selecting available mapped fields by header name."""
    required = tuple(required_fields if required_fields is not None else (fields or ()))
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not stats.mapped_fields:
        stats.mapped_fields = list(fields) if fields is not None else list(RULE_REQUIRED)
    source_files = sorted(Path(item) for item in files) if files is not None else _data_files(root, table)
    if not source_files:
        stats.add_issue(table, None, "no_data_files")
    for path in source_files:
        source = _relative(path, root)
        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
                available = list(pq.ParquetFile(path).schema_arrow.names)
            except ImportError as exc:
                raise RuntimeError("Parquet input requires pyarrow") from exc
            missing = sorted(set(required) - set(available))
            if missing:
                stats.add_issue(source, None, "missing_required_columns")
                continue
            selected = list(fields) if fields is not None else available
            selected = [name for name in selected if name in available]
            for frame, source_file, partition in _iter_parquet_rows(path, root, stats, selected, chunk_size):
                for column in selected:
                    if column.endswith("_id") or column in {"RULE_ID", "LIST_TAGS_ID"}:
                        frame[column] = frame[column].astype("string")
                frame["source_file"] = source_file
                frame["source_partition"] = partition
                yield _type_table_frame(stats.table, frame, stats)
            continue
        pending: list[dict[str, object]] = []
        for values, columns, source_file, partition, row_number in _raw_rows(path, root, stats):
            missing = sorted(set(required) - set(columns))
            if missing:
                stats.rows_invalid += 1
                stats.add_issue(source, row_number, "missing_required_columns")
                continue
            if len(values) != len(columns):
                stats.rows_invalid += 1
                stats.add_issue(source, row_number, "field_count_mismatch")
                continue
            record = dict(zip(columns, values))
            selected = list(fields) if fields is not None else list(columns)
            selected = [name for name in selected if name in record]
            output = {name: record.get(name) for name in selected}
            for name, value in list(output.items()):
                if name.endswith("_id") or name in {"RULE_ID", "LIST_TAGS_ID"}:
                    output[name] = _string(value)
            output["source_file"] = source_file
            output["source_partition"] = partition
            stats.rows_valid += 1
            stats.column_types.update({name: "string" for name in selected})
            pending.append(output)
            if len(pending) >= chunk_size:
                yield _type_table_frame(stats.table, pd.DataFrame.from_records(pending), stats)
                pending = []
        if pending:
            yield _type_table_frame(stats.table, pd.DataFrame.from_records(pending), stats)


def read_customer_info(root: str | Path, chunk_size: int = 100_000, stats: TableStats | None = None) -> Iterator[pd.DataFrame]:
    report = stats if stats is not None else TableStats("it_customer_info")
    aliases = dict(USER_COLUMN_ALIASES)
    report.mapped_fields = list(CUSTOMER_FIELDS)
    all_aliases = list(aliases)
    source_fields = list(dict.fromkeys([*CUSTOMER_FIELDS, *all_aliases]))
    for frame in _iter_simple_table(
        Path(root), "it_customer_info", source_fields, chunk_size, report,
        required_fields=(),
    ):
        rename = {old: new for old, new in aliases.items() if old in frame and new not in frame}
        frame = frame.rename(columns=rename)
        missing = sorted(set(CUSTOMER_FIELDS) - set(frame.columns))
        if missing:
            report.rows_invalid += len(frame)
            report.rows_valid -= len(frame)
            report.add_issue(str(frame.iloc[0].get("source_file", "it_customer_info")) if not frame.empty else "it_customer_info", None, "missing_required_columns")
            continue
        yield frame


def read_content_info(root: str | Path, chunk_size: int = 100_000, stats: TableStats | None = None) -> Iterator[pd.DataFrame]:
    base = Path(root)
    report = stats if stats is not None else TableStats("content_info")
    report.mapped_fields = list(CONTENT_FIELDS) + ["source_family", "content_family"]
    for table in CONTENT_TABLES:
        yield from read_content_table(base, table, chunk_size, report)


def read_content_table(
    root: str | Path,
    table: str,
    chunk_size: int = 100_000,
    stats: TableStats | None = None,
) -> Iterator[pd.DataFrame]:
    """Read one of the movie/music/VOD catalog tables without merging it."""
    if table not in CONTENT_TABLES:
        raise ValueError(f"Unsupported VNPT content table: {table}")
    source_family = CONTENT_TABLES[table]
    report = stats if stats is not None else TableStats(table)
    report.mapped_fields = list(CONTENT_FIELDS) + ["source_family", "content_family"]
    required = ("content_id", "content_name", "type_id", "content_status", "content_duration")
    for frame in _iter_simple_table(Path(root), table, CONTENT_FIELDS, chunk_size, report, required_fields=required):
        # Preserve the source classification. The legacy code has no
        # evidence-backed VOD -> movie/music/clip mapping.
        frame["source_family"] = source_family
        frame["content_family"] = source_family if source_family in {"movie", "music"} else pd.NA
        yield frame


def read_tags(root: str | Path, chunk_size: int = 100_000, stats: TableStats | None = None, files: Sequence[str | Path] | None = None) -> Iterator[pd.DataFrame]:
    report = stats if stats is not None else TableStats("tag_definitions")
    yield from _iter_simple_table(Path(root), "tag_definitions", TAG_FIELDS, chunk_size, report,
                                  required_fields=("tag_id", "tag_name"), files=files)


def read_content_tags(root: str | Path, chunk_size: int = 100_000, stats: TableStats | None = None, files: Sequence[str | Path] | None = None) -> Iterator[pd.DataFrame]:
    report = stats if stats is not None else TableStats("content_tags")
    yield from _iter_simple_table(Path(root), "content_tags", CONTENT_TAG_FIELDS, chunk_size, report,
                                  required_fields=("content_id", "tag_id"), files=files)


def read_rules(root: str | Path, chunk_size: int = 100_000, stats: TableStats | None = None, files: Sequence[str | Path] | None = None) -> Iterator[pd.DataFrame]:
    report = stats if stats is not None else TableStats("recommend_rule_full_info")
    yield from _iter_simple_table(Path(root), "recommend_rule_full_info", None, chunk_size, report,
                                  required_fields=RULE_REQUIRED, files=files)


def canonicalize_tag_data(content_tags: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    """Apply Recomtv's established content/tag join and active-tag rules."""
    return canonicalize_content_tags(content_tags, tags)


def inspect_screen_behavior(root: str | Path, stats: TableStats | None = None) -> Iterator[pd.DataFrame]:
    """Validate and count screen_behavior widths without trying to repair rows."""
    report = stats if stats is not None else TableStats("screen_behavior")
    report.mapped_fields = []
    files = _data_files(Path(root), "screen_behavior")
    if not files:
        report.add_issue("screen_behavior", None, "no_data_files")
    for path in files:
        for values, columns, source, _partition, row_number in _raw_rows(path, Path(root), report):
            if len(values) != len(columns):
                report.rows_invalid += 1
                report.add_issue(source, row_number, "field_count_mismatch")
            else:
                report.rows_valid += 1
                if not report.column_types:
                    report.column_types = {name: "string" for name in columns}
            # This iterator intentionally yields nothing: behavior is diagnostics-only.
    return iter(())


def write_report(root: str | Path, report_path: str | Path, stats: Iterable[TableStats]) -> None:
    payload = {
        "root": str(Path(root)),
        "tables": [entry.to_dict() for entry in stats],
        "privacy": "Row values are omitted; issues contain source, row number, and reason only.",
    }
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _consume(iterator: Iterable[pd.DataFrame]) -> None:
    for _ in iterator:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and read extracted VNPT Recomtv source tables")
    parser.add_argument("--root", default="data/data_new", help="VNPT extracted data root")
    parser.add_argument("--report", default="vnpt_reader_report.json", help="JSON diagnostics report path")
    parser.add_argument("--chunk-size", type=int, default=100_000)
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        parser.error("--chunk-size must be >= 1")
    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"Data root not found: {root}")
    report_tables = (
        "watch_history_v2", "it_customer_info", *CONTENT_TABLES,
        "tag_definitions", "content_tags", "recommend_rule_full_info", "screen_behavior",
    )
    stats = [TableStats(table) for table in report_tables]
    operations = (
        lambda: _consume(read_watch_history(root, args.chunk_size, stats[0])),
        lambda: _consume(read_customer_info(root, args.chunk_size, stats[1])),
        lambda: _consume(read_content_table(root, "vmp_content_movie_info_updated", args.chunk_size, stats[2])),
        lambda: _consume(read_content_table(root, "vmp_content_music_info_updated", args.chunk_size, stats[3])),
        lambda: _consume(read_content_table(root, "vmp_content_vod_info_updated", args.chunk_size, stats[4])),
        lambda: _consume(read_tags(root, args.chunk_size, stats[5])),
        lambda: _consume(read_content_tags(root, args.chunk_size, stats[6])),
        lambda: _consume(read_rules(root, args.chunk_size, stats[7])),
        lambda: _consume(inspect_screen_behavior(root, stats[8])),
    )
    for index, operation in enumerate(operations):
        try:
            operation()
        except Exception as exc:  # Record a safe technical class/message without row data.
            stats[index].add_issue(stats[index].table, None, f"reader_error:{type(exc).__name__}")
    write_report(root, args.report, stats)
    print(f"Report: {args.report}")
    print("Table totals: " + ", ".join(
        f"{entry.table}={entry.rows_valid}/{entry.rows_total} valid, {entry.rows_invalid} invalid, {entry.rows_recovered} recovered"
        for entry in stats
    ))
    return int(any(entry.rows_invalid or entry.issues for entry in stats))


if __name__ == "__main__":
    raise SystemExit(main())
