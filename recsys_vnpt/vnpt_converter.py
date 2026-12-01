"""Streaming converter from the legacy MyTV layout to VNPT's new schema.

The converter is deliberately separate from Prepare Data. It reads legacy
sources, uses ``data/data_new`` as a schema template, writes to a temporary
directory, then publishes the converted output directory.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import time
from typing import Callable, Iterable, Iterator, Mapping, Sequence
import uuid
import zlib

import pandas as pd

from recsys_vnpt.canonical import source_timestamp
from recsys_vnpt.data_sources import (
    REQUIRED_DURATION_COLUMNS,
    REQUIRED_USER_COLUMNS,
    USER_COLUMN_ALIASES,
)
from recsys_vnpt.paths import rule_info_path
from recsys_vnpt.vnpt_reader import (
    CONTENT_TABLES,
    RULE_REQUIRED,
)


DEFAULT_SOURCE = Path("data/data")
DEFAULT_TEMPLATE = Path("data/data_new")
DEFAULT_OUTPUT = Path("data/data_new_test")
DEFAULT_REPORT = Path("reports/vnpt_conversion_report.json")
CONTENT_SOURCE_PREFIXES = {
    "content_movie_2": "vmp_content_movie_info_updated",
    "music_video_2": "vmp_content_music_info_updated",
    # Confirmed by the user: the legacy clip family is stored in VNPT's VOD
    # catalog. Preserve the legacy type_id and VOD_CODE values unchanged.
    "content_clip_2": "vmp_content_vod_info_updated",
}
CONTENT_ALIASES = {
    "createdate": "create_date",
    "content_category_name": "movie_cate_name",
}
CONTENT_REQUIRED = ("content_id", "content_name", "type_id", "content_status", "content_duration")
TAG_SOURCE_NAMES = ("TAG_ID", "TAG_NAME", "TAG_TYPE", "STATUS", "UPDATED_DATE", "CREATED_DATE", "TAG_CATE")
CONTENT_TAG_SOURCE_NAMES = ("ID", "TAG_ID", "CONTENT_ID", "CONTENT_TYPE")


@dataclass
class TableConversion:
    table: str
    input_rows: int = 0
    converted_rows: int = 0
    invalid_rows: int = 0
    source_files: list[str] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)
    partitions: list[str] = field(default_factory=list)
    field_mapping: dict[str, str] = field(default_factory=dict)
    target_fields_set_null: list[str] = field(default_factory=list)
    source_fields_unmapped: list[str] = field(default_factory=list)
    issues: list[dict[str, object]] = field(default_factory=list)

    def issue(self, source: str, reason: str, count: int = 1) -> None:
        self.invalid_rows += count
        if len(self.issues) < 500:
            self.issues.append({"source": source, "reason": reason, "count": count})


@dataclass
class ConversionReport:
    source_root: str
    template_root: str
    output_root: str
    status: str = "started"
    limited_to_rows: int | None = None
    snapshot_date: str | None = None
    snapshot_date_basis: str | None = None
    customer_month: str | None = None
    customer_month_basis: str | None = None
    content_family_mapping: dict[str, str] = field(default_factory=lambda: {
        "movie": "vmp_content_movie_info_updated",
        "music": "vmp_content_music_info_updated",
        "clip": "vmp_content_vod_info_updated",
    })
    content_mapping_basis: str = "Existing Recomtv source-family classification; clip-to-VOD explicitly confirmed by the user."
    snapshot_selection_policy: str = "Keep every recognized catalog snapshot; select latest TAG.json and CONTENT_TO_TAG.json using the existing Prepare Data ordering."
    table_mapping: dict[str, str] = field(default_factory=lambda: {
        "duration/": "watch_history_v2",
        "month_mytv_info.parquet": "it_customer_info",
        "mytv_vmp_content/<snapshots>": "three vmp_content_*_info_updated tables",
        "tags/<latest TAG.json>": "tag_definitions",
        "content_tags/<latest CONTENT_TO_TAG.json>": "content_tags",
        "rule_info.parquet": "recommend_rule_full_info",
    })
    tables: dict[str, TableConversion] = field(default_factory=dict)
    unmapped_content_files: list[dict[str, str]] = field(default_factory=list)
    published: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        return result


@dataclass(frozen=True)
class ConversionConfig:
    source_root: Path = DEFAULT_SOURCE
    template_root: Path = DEFAULT_TEMPLATE
    output_root: Path = DEFAULT_OUTPUT
    report_path: Path = DEFAULT_REPORT
    snapshot_date: str | None = None
    customer_month: str | None = None
    max_rows: int | None = None
    chunk_size: int = 50_000
    rows_per_file: int = 100_000
    overwrite: bool = False


def _canonical_cell(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.isoformat(sep=" ")
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return str(value)
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _cell_text(value: object) -> str:
    value = _canonical_cell(value)
    if value is None:
        return r"\N"
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    text = str(value)
    if text == r"\N":
        # Source null markers are handled by _source_value before serialization.
        raise ValueError("literal VNPT null marker cannot be represented as non-null text")
    return text


def _source_value(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, str) and value == r"\N":
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def safe_output_paths(source_root: str | Path, template_root: str | Path, output_root: str | Path) -> tuple[Path, Path, Path]:
    source = Path(source_root).expanduser().resolve()
    template = Path(template_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source root not found: {source}")
    if not template.is_dir():
        raise FileNotFoundError(f"Template root not found: {template}")
    for readonly in (source, template):
        if output == readonly or readonly in output.parents or output in readonly.parents:
            raise ValueError("output_root must not overlap source_root or template_root")
    return source, template, output


def read_template_header(template_root: str | Path, table: str) -> list[str]:
    paths = sorted((Path(template_root) / table).rglob("_header.csv"))
    if not paths:
        raise FileNotFoundError(f"No _header.csv template for {table}")
    with paths[0].open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="|", quotechar='"'))
    if len(rows) != 1 or not rows[0] or any(not value for value in rows[0]) or len(set(rows[0])) != len(rows[0]):
        raise ValueError(f"Invalid header template: {paths[0]}")
    for other in paths[1:]:
        with other.open("r", encoding="utf-8-sig", newline="") as stream:
            other_rows = list(csv.reader(stream, delimiter="|", quotechar='"'))
        if other_rows != rows:
            raise ValueError(f"Template headers differ within table {table}")
    return rows[0]


def _case_index(source: Mapping[str, object]) -> dict[str, str]:
    index: dict[str, str] = {}
    for name in source:
        folded = str(name).casefold()
        if folded in index:
            raise ValueError(f"Source fields collide case-insensitively: {name}")
        index[folded] = str(name)
    return index


def map_named_record(
    source: Mapping[str, object],
    target_columns: Sequence[str],
    aliases: Mapping[str, str] | None = None,
) -> tuple[dict[str, object], dict[str, str]]:
    """Map same-name (case-insensitive) fields and explicitly declared aliases."""
    field_map = _compile_named_mapping(source.keys(), target_columns, aliases)
    return _apply_named_mapping(source, target_columns, field_map), field_map


def _compile_named_mapping(
    source_names: Iterable[object],
    target_columns: Sequence[str],
    aliases: Mapping[str, str] | None = None,
) -> dict[str, str]:
    index = _case_index({str(name): None for name in source_names})
    explicit: dict[str, str] = {}
    for source_name, target_name in (aliases or {}).items():
        folded = source_name.casefold()
        if folded in index:
            explicit[folded] = target_name
    field_map: dict[str, str] = {}
    target_lookup = {name.casefold(): name for name in target_columns}
    for source_folded, source_name in index.items():
        target_folded = explicit.get(source_folded, source_folded)
        if target_folded in target_lookup:
            target_name = target_lookup[target_folded]
            field_map[source_name] = target_name
    return field_map


def _apply_named_mapping(
    source: Mapping[str, object],
    target_columns: Sequence[str],
    field_map: Mapping[str, str],
) -> dict[str, object]:
    mapped: dict[str, object] = {name: None for name in target_columns}
    for source_name, target_name in field_map.items():
        mapped[target_name] = _source_value(source.get(source_name))
    return mapped


def partition_from_timestamp(value: object, monthly: bool = False) -> str:
    if value is None or value is pd.NA or value is pd.NaT:
        raise ValueError("timestamp is missing; provide source snapshot metadata")
    if monthly and isinstance(value, str) and re.fullmatch(r"\d{6}", value.strip()):
        return f"data_month={value.strip()}"
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        raise ValueError(f"timestamp cannot be parsed: {value}")
    return f"data_month={timestamp:%Y%m}" if monthly else f"data_date={timestamp:%Y%m%d}"


class DeflatePartitionWriter:
    """Write pipe-delimited UTF-8 zlib files and publish _SUCCESS on finish."""

    def __init__(self, output_root: str | Path, table: str, columns: Sequence[str], rows_per_file: int = 100_000):
        if rows_per_file < 1:
            raise ValueError("rows_per_file must be >= 1")
        self.output_root = Path(output_root)
        self.table = table
        self.columns = list(columns)
        self.rows_per_file = rows_per_file
        self._file_counts: dict[str, int] = {}
        self._partitions: set[str] = set()
        self.files: list[Path] = []

    def _ensure_header(self, partition: str) -> Path:
        folder = self.output_root / self.table / partition
        folder.mkdir(parents=True, exist_ok=True)
        header = folder / "_header.csv"
        payload = io.StringIO(newline="")
        csv.writer(payload, delimiter="|", quotechar='"', lineterminator="\n").writerow(self.columns)
        line = payload.getvalue()
        if header.exists() and header.read_text(encoding="utf-8") != line:
            raise ValueError(f"Output partition header conflict: {header}")
        if not header.exists():
            header.write_text(line, encoding="utf-8", newline="")
        self._partitions.add(partition)
        return folder

    def write(self, partition: str, records: Sequence[Mapping[str, object]]) -> list[Path]:
        if not records:
            return []
        folder = self._ensure_header(partition)
        written: list[Path] = []
        for offset in range(0, len(records), self.rows_per_file):
            chunk = records[offset:offset + self.rows_per_file]
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer, delimiter="|", quotechar='"', quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            for record in chunk:
                writer.writerow([_cell_text(record.get(column)) for column in self.columns])
            file_index = self._file_counts.get(partition, 0)
            self._file_counts[partition] = file_index + 1
            path = folder / f"{file_index:06d}_0.deflate"
            path.write_bytes(zlib.compress(buffer.getvalue().encode("utf-8")))
            self.files.append(path)
            written.append(path)
        return written

    def finish(self) -> None:
        for partition in sorted(self._partitions):
            success = self.output_root / self.table / partition / "_SUCCESS"
            success.write_bytes(b"")


class _JsonStream:
    def __init__(self, path: Path, block_size: int = 1024 * 1024):
        self.stream = path.open("r", encoding="utf-8")
        self.decoder = json.JSONDecoder()
        self.block_size = block_size
        self.buffer = ""
        self.position = 0
        self.eof = False

    def close(self) -> None:
        self.stream.close()

    def _fill(self) -> None:
        if self.eof:
            return
        if self.position:
            self.buffer = self.buffer[self.position:]
            self.position = 0
        block = self.stream.read(self.block_size)
        if block:
            self.buffer += block
        else:
            self.eof = True

    def skip_space(self) -> None:
        while True:
            while self.position < len(self.buffer) and self.buffer[self.position].isspace():
                self.position += 1
            if self.position < len(self.buffer) or self.eof:
                return
            self._fill()

    def peek(self) -> str:
        self.skip_space()
        if self.position >= len(self.buffer):
            return ""
        return self.buffer[self.position]

    def consume(self, expected: str) -> None:
        actual = self.peek()
        if actual != expected:
            raise ValueError(f"Invalid JSON structure: expected {expected!r}")
        self.position += 1

    def decode(self) -> object:
        while True:
            self.skip_space()
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.position)
                self.position = end
                return value
            except json.JSONDecodeError:
                if self.eof:
                    raise
                self._fill()


def iter_json_records(path: str | Path, chunk_size: int = 50_000) -> Iterator[list[dict[str, object]]]:
    """Yield bounded batches from a JSON array; a JSON object is one record."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    stream = _JsonStream(Path(path))
    batch: list[dict[str, object]] = []
    try:
        root_kind = stream.peek()
        if root_kind == "[":
            stream.consume("[")
            while stream.peek() != "]":
                value = stream.decode()
                if isinstance(value, dict):
                    batch.append(value)
                    if len(batch) >= chunk_size:
                        yield batch
                        batch = []
                delimiter = stream.peek()
                if delimiter == ",":
                    stream.consume(",")
                elif delimiter != "]":
                    raise ValueError("Invalid JSON array delimiter")
            stream.consume("]")
        elif root_kind == "{":
            value = stream.decode()
            if isinstance(value, dict):
                batch.append(value)
        else:
            raise ValueError("Expected a JSON array or object")
        if batch:
            yield batch
    finally:
        stream.close()


def _template_parquet_schema(template_root: Path, table: str):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Parquet conversion requires pyarrow") from exc
    files = sorted((template_root / table).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet schema template for {table}")
    return pq.ParquetFile(files[0]).schema_arrow


def _target_tables(template_root: Path) -> dict[str, list[str]]:
    tables = (
        "watch_history_v2", "it_customer_info", *CONTENT_TABLES,
        "tag_definitions", "content_tags",
    )
    return {table: read_template_header(template_root, table) for table in tables}


def _template_customer_month(template_root: Path) -> str | None:
    folder = template_root / "it_customer_info"
    months = [
        match.group(1)
        for path in folder.rglob("*") if path.is_dir()
        if (match := re.fullmatch(r"data_month=(20\d{4})", path.name))
    ] if folder.is_dir() else []
    return max(months) if months else None


def _date_from_path(path: Path, fallback: str | None = None) -> str:
    stamp = source_timestamp(path)
    if stamp != pd.Timestamp.min:
        return f"{stamp:%Y%m%d}"
    parent = path.parent.name
    if re.fullmatch(r"20\d{6}", parent):
        return parent
    if fallback and re.fullmatch(r"20\d{6}", fallback):
        return fallback
    raise ValueError(f"No source snapshot date for {path.name}")


def _normalised_month(value: object, fallback: str | None) -> str:
    value = _source_value(value)
    if value is not None:
        text = str(value).strip()
        if re.fullmatch(r"\d{6}", text):
            return text
        digits = re.sub(r"\D", "", text)
        if len(digits) >= 6 and digits[:4] != "1970":
            month = digits[:6]
            if 1 <= int(month[-2:]) <= 12:
                return month
    if fallback and re.fullmatch(r"20\d{4}", fallback) and 1 <= int(fallback[-2:]) <= 12:
        return fallback
    raise ValueError("No valid source or template customer month; provide --customer-month YYYYMM")


def _add_mapping_stats(stats: TableConversion, source_record: Mapping[str, object], mapping: Mapping[str, str], target_columns: Sequence[str]) -> None:
    stats.field_mapping.update(mapping)
    stats.source_fields_unmapped = sorted(set(stats.source_fields_unmapped) | (set(map(str, source_record)) - set(mapping)))
    stats.target_fields_set_null = sorted(set(stats.target_fields_set_null) | (set(target_columns) - set(mapping.values())))


def _write_deflate_table(
    writer: DeflatePartitionWriter,
    stats: TableConversion,
    partition: str,
    records: list[dict[str, object]],
) -> None:
    if not records:
        return
    files = writer.write(partition, records)
    stats.output_files.extend(path.relative_to(writer.output_root).as_posix() for path in files)
    stats.partitions = sorted(set(stats.partitions) | {partition})
    stats.converted_rows += len(records)


def _emit_progress(
    progress: Callable[[str], None] | None,
    phase: str,
    stats: TableConversion,
    source: str = "",
    file_index: int | None = None,
    file_total: int | None = None,
) -> None:
    if progress is None:
        return
    file_status = f"file {file_index}/{file_total}" if file_index is not None and file_total is not None else ""
    source_label = source.replace("\\", "/").rsplit("/", 1)[-1]
    if len(source_label) > 48:
        source_label = f"…{source_label[-47:]}"
    details = " | ".join(value for value in (f"read {stats.input_rows:,}", f"written {stats.converted_rows:,}", file_status, source_label) if value)
    progress(f"{phase} | {stats.table} | {details}")


def _convert_duration(
    source_root: Path,
    writer: DeflatePartitionWriter,
    target_columns: Sequence[str],
    stats: TableConversion,
    chunk_size: int,
    max_rows: int | None,
    progress: Callable[[str], None] | None = None,
) -> None:
    folder = source_root / "duration"
    paths = sorted([*folder.glob("*.csv"), *folder.glob("*.parquet")])
    if not paths:
        stats.issue("duration", "no_source_files")
        return
    remaining = max_rows
    _emit_progress(progress, "convert", stats, "starting", 0, len(paths))
    for path_index, path in enumerate(paths, start=1):
        stats.source_files.append(path.relative_to(source_root).as_posix())
        if path.suffix.lower() == ".csv":
            header = list(pd.read_csv(path, nrows=0).columns)
            missing = sorted((set(REQUIRED_DURATION_COLUMNS) | {"create_date"}) - set(header))
            if missing:
                stats.issue(path.name, "missing_required_columns")
                _emit_progress(progress, "skip missing columns", stats, path.name, path_index, len(paths))
                continue
            source_columns = header
            chunks = pd.read_csv(path, dtype="string", keep_default_na=False, na_filter=False, chunksize=chunk_size)
        else:
            try:
                import pyarrow.parquet as pq
                parquet = pq.ParquetFile(path)
                available = list(parquet.schema_arrow.names)
                missing = sorted((set(REQUIRED_DURATION_COLUMNS) | {"create_date"}) - set(available))
                if missing:
                    stats.issue(path.name, "missing_required_columns")
                    _emit_progress(progress, "skip missing columns", stats, path.name, path_index, len(paths))
                    continue
                source_columns = available
                chunks = (batch.to_pandas().astype("string") for batch in parquet.iter_batches(batch_size=chunk_size))
            except ImportError as exc:
                raise RuntimeError("Parquet duration input requires pyarrow") from exc
        schema_record = dict.fromkeys(source_columns)
        schema_mapping = _compile_named_mapping(source_columns, target_columns)
        _add_mapping_stats(stats, schema_record, schema_mapping, target_columns)
        for frame in chunks:
            if remaining is not None:
                if remaining <= 0:
                    break
                frame = frame.head(remaining)
                remaining -= len(frame)
            stats.input_rows += len(frame)
            groups: dict[str, list[dict[str, object]]] = {}
            for source_row in frame.to_dict(orient="records"):
                source_row = {name: _source_value(value) for name, value in source_row.items()}
                mapped = _apply_named_mapping(source_row, target_columns, schema_mapping)
                required_missing = [name for name in (*REQUIRED_DURATION_COLUMNS, "create_date") if mapped.get(name) is None]
                try:
                    duration = float(str(mapped.get("duration", "")).strip())
                    date = pd.to_datetime(mapped.get("create_date"), errors="coerce")
                    if not math.isfinite(duration) or pd.isna(date):
                        raise ValueError
                    partition = f"data_date={date:%Y%m%d}"
                except (TypeError, ValueError, OverflowError):
                    stats.issue(path.name, "invalid_duration_or_create_date")
                    continue
                if required_missing:
                    stats.issue(path.name, "missing_required_value")
                    continue
                mapped["duration"] = str(source_row.get("duration"))
                groups.setdefault(partition, []).append(mapped)
            for partition, records in groups.items():
                _write_deflate_table(writer, stats, partition, records)
            _emit_progress(progress, "convert", stats, path.name, path_index, len(paths))
            if remaining is not None and remaining <= 0:
                break
        if remaining is not None and remaining <= 0:
            break


def _convert_customer(
    source_root: Path,
    stage: Path,
    target_columns: Sequence[str],
    stats: TableConversion,
    config: ConversionConfig,
    writer: DeflatePartitionWriter,
    month_fallback: str | None,
    progress: Callable[[str], None] | None = None,
) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Customer metadata conversion requires pyarrow") from exc
    source_path = source_root / "month_mytv_info.parquet"
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing source user metadata: {source_path}")
    stats.source_files.append(source_path.relative_to(source_root).as_posix())
    parquet = pq.ParquetFile(source_path)
    aliases = dict(USER_COLUMN_ALIASES)
    required_targets = set(REQUIRED_USER_COLUMNS)
    source_names = list(parquet.schema_arrow.names)
    source_to_target: dict[str, str] = {}
    for source_name in source_names:
        folded = source_name.casefold()
        target = next((column for column in target_columns if column.casefold() == folded), None)
        if target is None:
            alias_target = next((value for alias, value in aliases.items() if alias.casefold() == folded), None)
            target = next((column for column in target_columns if alias_target and column.casefold() == alias_target.casefold()), None)
        if target:
            source_to_target[source_name] = target
    missing = sorted(name for name in required_targets if name not in source_to_target.values())
    if missing:
        raise ValueError(f"User metadata cannot map required columns: {missing}")
    stats.field_mapping.update(source_to_target)
    if "time_month" in source_names and "time_month" not in target_columns:
        stats.field_mapping["time_month"] = "data_month partition"
    if "time_month" in target_columns and "time_month" not in source_to_target.values():
        stats.field_mapping["<template data_month partition>"] = "time_month"
    stats.source_fields_unmapped = sorted(set(source_names) - set(source_to_target) - {"time_month"})
    stats.target_fields_set_null = sorted(set(target_columns) - set(stats.field_mapping.values()))
    remaining = config.max_rows
    _emit_progress(progress, "convert", stats, source_path.name, 0, 1)
    for batch in parquet.iter_batches(batch_size=config.chunk_size):
        batch_records = batch.to_pylist()
        if remaining is not None:
            if remaining <= 0:
                break
            batch_records = batch_records[:remaining]
            remaining -= len(batch_records)
        stats.input_rows += len(batch_records)
        groups: dict[str, list[dict[str, object]]] = {}
        for source_row in batch_records:
            record = {column: None for column in target_columns}
            for source_name, target_name in source_to_target.items():
                value = _source_value(source_row.get(source_name))
                record[target_name] = None if value is None else str(value)
            try:
                month = _normalised_month(source_row.get("time_month"), month_fallback)
            except ValueError:
                stats.issue(source_path.name, "missing_customer_snapshot_month")
                continue
            if "time_month" in target_columns:
                record["time_month"] = month
            groups.setdefault(f"data_month={month}", []).append(record)
        for partition, records in groups.items():
            files = writer.write(partition, records)
            stats.output_files.extend(path.relative_to(stage).as_posix() for path in files)
            stats.partitions = sorted(set(stats.partitions) | {partition})
            stats.converted_rows += len(records)
        _emit_progress(progress, "convert", stats, source_path.name, 1, 1)
    if stats.input_rows == 0:
        stats.issue(source_path.name, "no_source_rows")


def _convert_json_table(
    source_paths: Sequence[Path],
    source_root: Path,
    table: str,
    target_columns: Sequence[str],
    stats: TableConversion,
    writer: DeflatePartitionWriter,
    config: ConversionConfig,
    aliases: Mapping[str, str] | None = None,
    snapshot_column: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> None:
    remaining = config.max_rows
    if not source_paths:
        stats.issue(table, "no_source_files")
        return
    _emit_progress(progress, "convert", stats, "starting", 0, len(source_paths))
    for path_index, path in enumerate(source_paths, start=1):
        stats.source_files.append(path.relative_to(source_root).as_posix())
        try:
            date = _date_from_path(path, config.snapshot_date)
        except ValueError:
            stats.issue(path.name, "missing_source_snapshot_date")
            _emit_progress(progress, "skip missing date", stats, path.name, path_index, len(source_paths))
            continue
        partition = f"data_date={date}"
        mapping_record_seen = False
        source_names_seen: set[str] = set()
        field_map: dict[str, str] = {}
        for batch in iter_json_records(path, config.chunk_size):
            if remaining is not None:
                if remaining <= 0:
                    return
                batch = batch[:remaining]
                remaining -= len(batch)
            stats.input_rows += len(batch)
            records: list[dict[str, object]] = []
            for source_record in batch:
                new_names = set(map(str, source_record)) - source_names_seen
                if not mapping_record_seen or new_names:
                    source_names_seen.update(new_names)
                    field_map = _compile_named_mapping(source_names_seen, target_columns, aliases)
                    _add_mapping_stats(stats, {name: None for name in source_names_seen}, field_map, target_columns)
                    mapping_record_seen = True
                mapped = _apply_named_mapping(source_record, target_columns, field_map)
                if snapshot_column and snapshot_column in target_columns and mapped.get(snapshot_column) is None:
                    mapped[snapshot_column] = date
                    stats.field_mapping[f"<source snapshot date>"] = snapshot_column
                    stats.target_fields_set_null = sorted(set(target_columns) - set(stats.field_mapping.values()))
                required = CONTENT_REQUIRED if table in CONTENT_TABLES else ("tag_id", "tag_name") if table == "tag_definitions" else ("content_id", "tag_id")
                if any(mapped.get(column) is None for column in required):
                    stats.issue(path.name, "missing_required_value")
                    continue
                if "partition_date" in target_columns and mapped.get("partition_date") is None:
                    mapped["partition_date"] = date
                records.append(mapped)
            _write_deflate_table(writer, stats, partition, records)
            _emit_progress(progress, "convert", stats, path.name, path_index, len(source_paths))


def _content_sources(source_root: Path) -> tuple[dict[str, list[Path]], list[dict[str, str]]]:
    result = {table: [] for table in CONTENT_TABLES}
    unmapped: list[dict[str, str]] = []
    folder = source_root / "mytv_vmp_content"
    for path in sorted(folder.rglob("*.json")) if folder.is_dir() else []:
        if "overall_content" in path.parts:
            continue
        name = path.name.lower()
        matched = None
        for prefix, table in CONTENT_SOURCE_PREFIXES.items():
            if name.startswith(prefix):
                matched = table
                break
        if matched:
            result[matched].append(path)
        elif any(token in name for token in ("content_", "music_video_", "movie_series_", "livestream", "stage_content", "short_")):
            unmapped.append({"source": path.relative_to(source_root).as_posix(), "reason": "legacy_content_family_not_used_by_prepare"})
    return result, unmapped


def _convert_rules(
    source_root: Path,
    template_root: Path,
    stage: Path,
    project_root: Path,
    stats: TableConversion,
    config: ConversionConfig,
    snapshot_date: str,
    progress: Callable[[str], None] | None = None,
) -> None:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Rule metadata conversion requires pyarrow") from exc
    candidate = source_root / "rule_info.parquet"
    source_path = candidate if candidate.is_file() else rule_info_path(project_root)
    if not source_path.is_file():
        raise FileNotFoundError("Cannot resolve legacy rule_info.parquet")
    target_schema = _template_parquet_schema(template_root, "recommend_rule_full_info")
    source = pq.ParquetFile(source_path)
    source_names = list(source.schema_arrow.names)
    folded = {name.casefold(): name for name in source_names}
    target_names = list(target_schema.names)
    missing = [name for name in RULE_REQUIRED if name.casefold() not in folded]
    if missing:
        raise ValueError(f"Rule source is missing required fields: {missing}")
    stats.source_files.append(source_path.name)
    target_by_fold = {name.casefold(): name for name in target_names}
    stats.field_mapping = {source_name: target_by_fold[source_name.casefold()] for source_name in source_names if source_name.casefold() in target_by_fold}
    stats.source_fields_unmapped = sorted(set(source_names) - set(stats.field_mapping))
    stats.target_fields_set_null = sorted(set(target_names) - set(stats.field_mapping.values()))
    output_partition = f"data_date={snapshot_date}"
    out_folder = stage / "recommend_rule_full_info" / output_partition
    out_folder.mkdir(parents=True, exist_ok=True)
    out_path = out_folder / "rule_update_final.parquet"
    parquet_writer = pq.ParquetWriter(out_path, target_schema)
    remaining = config.max_rows
    _emit_progress(progress, "convert", stats, source_path.name, 0, 1)
    try:
        for batch in source.iter_batches(batch_size=config.chunk_size):
            if remaining is not None:
                if remaining <= 0:
                    break
                batch = batch.slice(0, remaining)
                remaining -= batch.num_rows
            arrays = []
            for target_field in target_schema:
                source_name = folded.get(target_field.name.casefold())
                if source_name is None:
                    arrays.append(pa.nulls(batch.num_rows, type=target_field.type))
                    continue
                source_array = batch.column(source_names.index(source_name))
                try:
                    arrays.append(pc.cast(source_array, target_field.type, safe=True))
                except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError) as exc:
                    raise ValueError(f"Cannot cast rule field {source_name} to template type {target_field.type}") from exc
            table = pa.Table.from_arrays(arrays, schema=target_schema)
            parquet_writer.write_table(table, row_group_size=config.chunk_size)
            stats.input_rows += batch.num_rows
            stats.converted_rows += batch.num_rows
            _emit_progress(progress, "convert", stats, source_path.name, 1, 1)
    finally:
        parquet_writer.close()
    stats.output_files.append(out_path.relative_to(stage).as_posix())
    stats.partitions = [output_partition]
    (out_folder / "_SUCCESS").write_bytes(b"")
    if stats.input_rows == 0:
        stats.issue(source_path.name, "no_source_rows")


def _finish_writers(writers: Iterable[DeflatePartitionWriter]) -> None:
    for writer in writers:
        writer.finish()


def _write_report(path: Path, report: ConversionReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _validate_report_path(report_path: Path, source: Path, template: Path, output: Path) -> None:
    resolved = report_path.expanduser().resolve()
    for readonly in (source, template):
        if resolved == readonly or readonly in resolved.parents:
            raise ValueError("report path must not be inside source_root or template_root")
    if resolved == output or output in resolved.parents:
        raise ValueError("report path must not be inside output_root")


def _resolve_snapshot_date(explicit_date: str | None, tables: Mapping[str, TableConversion]) -> tuple[str, str]:
    if explicit_date is not None:
        if not re.fullmatch(r"20\d{6}", explicit_date):
            raise ValueError("snapshot_date must use YYYYMMDD")
        return explicit_date, "explicit --snapshot-date"
    source_dates = [
        match.group(1)
        for table in tables.values()
        for partition in table.partitions
        if (match := re.fullmatch(r"data_date=(20\d{6})", partition))
    ]
    if not source_dates:
        raise ValueError("Cannot infer rule partition date: no source data_date partitions were found")
    return max(source_dates), "latest data_date partition derived from converted legacy data"


def convert(config: ConversionConfig, progress_callback: Callable[[str], None] | None = None) -> ConversionReport:
    source, template, output = safe_output_paths(config.source_root, config.template_root, config.output_root)
    _validate_report_path(Path(config.report_path), source, template, output)
    if output.exists() and not config.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output}")
    if config.max_rows is not None and config.max_rows < 1:
        raise ValueError("max_rows must be >= 1")
    if config.chunk_size < 1 or config.rows_per_file < 1:
        raise ValueError("chunk_size and rows_per_file must be >= 1")
    if config.snapshot_date is not None and not re.fullmatch(r"20\d{6}", config.snapshot_date):
        raise ValueError("snapshot_date must use YYYYMMDD")

    headers = _target_tables(template)
    customer_month_fallback = config.customer_month or _template_customer_month(template)
    report = ConversionReport(
        source_root=str(source), template_root=str(template), output_root=str(output),
        status="started", limited_to_rows=config.max_rows,
        snapshot_date=config.snapshot_date, customer_month=customer_month_fallback,
        customer_month_basis=("--customer-month override" if config.customer_month else "source time_month when available; otherwise template partition"),
    )
    content_paths, unmapped = _content_sources(source)
    report.unmapped_content_files = unmapped
    for table in ("watch_history_v2", "it_customer_info", *CONTENT_TABLES, "tag_definitions", "content_tags", "recommend_rule_full_info"):
        report.tables[table] = TableConversion(table)
    stage = output.with_name(f".{output.name}.stage-{uuid.uuid4().hex}")
    writers: dict[str, DeflatePartitionWriter] = {}
    try:
        stage.mkdir(parents=True, exist_ok=False)
        _emit_progress(progress_callback, "stage", TableConversion("all tables"), "starting source conversion")
        for table, columns in headers.items():
            if table != "it_customer_info":
                writers[table] = DeflatePartitionWriter(stage, table, columns, config.rows_per_file)

        _convert_duration(source, writers["watch_history_v2"], headers["watch_history_v2"],
                          report.tables["watch_history_v2"], config.chunk_size, config.max_rows, progress_callback)
        customer_stats = report.tables["it_customer_info"]
        customer_writer = DeflatePartitionWriter(stage, "it_customer_info", headers["it_customer_info"], config.rows_per_file)
        _convert_customer(source, stage, headers["it_customer_info"], customer_stats, config,
                          customer_writer, customer_month_fallback, progress_callback)
        writers["it_customer_info"] = customer_writer

        for table in CONTENT_TABLES:
            table_stats = report.tables[table]
            aliases = dict(CONTENT_ALIASES)
            if table != "vmp_content_movie_info_updated":
                aliases.pop("content_category_name", None)
            if table in content_paths:
                _convert_json_table(content_paths[table], source, table, headers[table], table_stats,
                                    writers[table], config, aliases=aliases, snapshot_column="filename_date",
                                    progress=progress_callback)
            else:
                table_stats.issue(table, "no_source_files")

        tags = sorted((source / "tags").rglob("TAG.json")) if (source / "tags").is_dir() else []
        content_tags = sorted((source / "content_tags").rglob("CONTENT_TO_TAG.json")) if (source / "content_tags").is_dir() else []
        _convert_json_table(tags[-1:] if tags else [], source, "tag_definitions", headers["tag_definitions"],
                            report.tables["tag_definitions"], writers["tag_definitions"], config,
                            snapshot_column="partition_date", progress=progress_callback)
        _convert_json_table(content_tags[-1:] if content_tags else [], source, "content_tags", headers["content_tags"],
                            report.tables["content_tags"], writers["content_tags"], config,
                            snapshot_column="partition_date", progress=progress_callback)

        resolved_snapshot_date, snapshot_basis = _resolve_snapshot_date(config.snapshot_date, report.tables)
        report.snapshot_date = resolved_snapshot_date
        report.snapshot_date_basis = snapshot_basis
        _convert_rules(source, template, stage, Path(__file__).resolve().parents[1],
                       report.tables["recommend_rule_full_info"], config, resolved_snapshot_date, progress_callback)
        _finish_writers(writers.values())
        _emit_progress(progress_callback, "publish", TableConversion("all tables"), "publishing converted files")
        if output.exists():
            backup = output.with_name(f".{output.name}.backup-{uuid.uuid4().hex}")
            os.replace(output, backup)
            try:
                os.replace(stage, output)
            except Exception:
                os.replace(backup, output)
                raise
            shutil.rmtree(backup)
        else:
            os.replace(stage, output)
        report.status = "complete"
        report.published = True
        _emit_progress(progress_callback, "complete", TableConversion("all tables"), str(output))
    except Exception as exc:
        report.status = "failed"
        report.error = str(exc)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        _write_report(Path(config.report_path), report)
        raise
    _write_report(Path(config.report_path), report)
    return report


def convert_customer_only(config: ConversionConfig, progress_callback: Callable[[str], None] | None = None) -> ConversionReport:
    """Refresh only customer metadata in an already converted output tree."""
    source, template, output = safe_output_paths(config.source_root, config.template_root, config.output_root)
    if not output.is_dir():
        raise FileNotFoundError(f"Existing converted output is required for --customer-only: {output}")
    _validate_report_path(Path(config.report_path), source, template, output)
    if config.max_rows is not None and config.max_rows < 1:
        raise ValueError("max_rows must be >= 1")
    if config.chunk_size < 1 or config.rows_per_file < 1:
        raise ValueError("chunk_size and rows_per_file must be >= 1")

    target_columns = read_template_header(template, "it_customer_info")
    month_fallback = config.customer_month or _template_customer_month(template)
    report = ConversionReport(
        source_root=str(source), template_root=str(template), output_root=str(output),
        status="started", limited_to_rows=config.max_rows,
        customer_month=month_fallback,
        customer_month_basis=("--customer-month override" if config.customer_month else "source time_month when available; otherwise template partition"),
    )
    stats = TableConversion("it_customer_info")
    report.tables[stats.table] = stats
    stage = output.with_name(f".{output.name}.customer-stage-{uuid.uuid4().hex}")
    writer = DeflatePartitionWriter(stage, stats.table, target_columns, config.rows_per_file)
    try:
        stage.mkdir(parents=True, exist_ok=False)
        _convert_customer(source, stage, target_columns, stats, config, writer, month_fallback, progress_callback)
        _finish_writers([writer])
        staged_table = stage / stats.table
        if not staged_table.is_dir():
            raise ValueError("No customer rows were written; check the source user metadata fields")

        target_table = output / stats.table
        target_table.mkdir(parents=True, exist_ok=True)
        for staged_partition in staged_table.iterdir():
            destination = target_table / staged_partition.name
            backup = target_table / f".{staged_partition.name}.backup-{uuid.uuid4().hex}"
            if destination.exists():
                os.replace(destination, backup)
            try:
                os.replace(staged_partition, destination)
            except Exception:
                if backup.exists():
                    os.replace(backup, destination)
                raise
            if backup.exists():
                shutil.rmtree(backup)
        report.status = "complete"
        report.published = True
        _emit_progress(progress_callback, "complete", stats, f"updated {output / stats.table}")
    except Exception as exc:
        report.status = "failed"
        report.error = str(exc)
        _write_report(Path(config.report_path), report)
        raise
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
    _write_report(Path(config.report_path), report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert legacy MyTV files to VNPT's new data layout")
    parser.add_argument("--source-root", default=str(DEFAULT_SOURCE))
    parser.add_argument("--template-root", default=str(DEFAULT_TEMPLATE))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--snapshot-date", default=None, help="Optional YYYYMMDD override for the rules output partition; defaults to the latest source date partition")
    parser.add_argument("--customer-month", default=None, help="YYYYMM fallback when source time_month is absent")
    parser.add_argument("--customer-only", action="store_true", help="Update only it_customer_info in an existing output tree")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row limit per source table for a smoke conversion")
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--rows-per-file", type=int, default=100_000)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output after conversion")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = ConversionConfig(
        source_root=Path(args.source_root), template_root=Path(args.template_root),
        output_root=Path(args.output_root), report_path=Path(args.report),
        snapshot_date=args.snapshot_date, customer_month=args.customer_month,
        max_rows=args.max_rows, chunk_size=args.chunk_size,
        rows_per_file=args.rows_per_file, overwrite=args.overwrite,
    )
    progress_started = time.perf_counter()

    def show_progress(message: str) -> None:
        elapsed = time.perf_counter() - progress_started
        line = f"[{elapsed:,.0f}s] {message}"
        print("\r" + line[:180].ljust(180), end="", flush=True)

    try:
        if args.customer_only:
            report = convert_customer_only(config, progress_callback=show_progress)
        else:
            report = convert(config, progress_callback=show_progress)
    except Exception as exc:
        print()
        print(f"Conversion failed: {type(exc).__name__}: {exc}")
        return 1
    print()
    print(f"Conversion {report.status}: {report.output_root}")
    for table, stats in report.tables.items():
        print(f"{table}: {stats.converted_rows}/{stats.input_rows} rows written; {stats.invalid_rows} skipped; {len(stats.partitions)} partitions")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
