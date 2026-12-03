"""Raw MyTV sources to canonical artifacts.

Everything upstream of temporal label building: streaming the duration logs,
resolving identities, auditing what the catalog can and cannot serve, and
writing the canonical parquet set.
"""


from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Iterable

import pandas as pd

from recsys_vnpt.canonical import (
    normalize_data_end_at,
    read_partitioned_interactions_until,
    ContentSnapshot,
    cache_fingerprint,
    cache_is_current,
    canonicalize_behavior_events,
    canonicalize_content_tags,
    canonicalize_content_versions,
    canonicalize_contents,
    normalize_identifier,
    normalize_user_metadata,
    normalize_username,
    source_timestamp,
    write_partitioned_interactions,
)
from recsys_vnpt.data_sources import detect_data_format, load_user_metadata, resolve_user_metadata_path
from recsys_vnpt.engagement import (
    DEFAULT_SESSION_GAP_MINUTES,
    DEFAULT_TARGET_VERSION,
    apply_atomic_duration,
    build_playback_events,
    fit_label_contract,
)
from recsys_vnpt.impressions import build_impressions
from recsys_vnpt.metrics_schema import MetricBundle
from recsys_vnpt.metrics_store import (
    MetricsStore,
    create_manifest,
    evaluate_gate,
    render_markdown,
)
from recsys_vnpt.paths import data_artifact_path, rule_info_path, source_artifact_path, source_root
from recsys_vnpt.rule_assembly import SPECIAL_RULES
from recsys_vnpt.source_manifest import (
    build_source_artifacts,
    manifest_fingerprint,
    schema_hash,
    write_source_manifest,
)

VNPT_WATCH_CACHE_VERSION = "vnpt-watch-fast-v5"


def _notify_progress(callback, event: str, **fields: Any) -> None:
    if callback is not None:
        callback(event, **fields)

def _json_frame(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return pd.DataFrame(item for item in payload if isinstance(item, dict))
    if isinstance(payload, dict) and payload and all(isinstance(value, dict) for value in payload.values()):
        return pd.DataFrame(payload.values())
    if isinstance(payload, dict):
        return pd.DataFrame([payload])
    raise ValueError(f"Unsupported JSON root in {path}: {type(payload).__name__}")


def _reader_snapshot_timestamp(filename_date: Any, source_partition: Any) -> pd.Timestamp:
    value = None if filename_date is None or pd.isna(filename_date) else str(filename_date).strip()
    if value:
        if len(value) == 8 and value.isdigit():
            timestamp = pd.to_datetime(value, format="%Y%m%d", errors="coerce")
        else:
            timestamp = pd.to_datetime(value, errors="coerce")
        if pd.notna(timestamp):
            return pd.Timestamp(timestamp)
    partition = "" if source_partition is None or pd.isna(source_partition) else str(source_partition)
    if partition.startswith("data_date="):
        timestamp = pd.to_datetime(partition.split("=", 1)[1], format="%Y%m%d", errors="coerce")
        if pd.notna(timestamp):
            return pd.Timestamp(timestamp)
    raise ValueError("VNPT content rows need filename_date or a data_date partition")


def _reader_snapshot_timestamps(filename_dates: pd.Series, source_partitions: pd.Series) -> pd.Series:
    values = filename_dates.astype("string").str.strip()
    timestamps = pd.Series(pd.NaT, index=filename_dates.index, dtype="datetime64[ns]")
    compact = values.str.fullmatch(r"\d{8}", na=False)
    timestamps.loc[compact] = pd.to_datetime(values.loc[compact], format="%Y%m%d", errors="coerce")
    other = values.notna() & values.ne("") & ~compact
    timestamps.loc[other] = pd.to_datetime(values.loc[other], errors="coerce")
    partitions = source_partitions.astype("string")
    partition_dates = partitions.str.extract(r"^data_date=(\d{8})$", expand=False)
    fallback = timestamps.isna() & partition_dates.notna()
    timestamps.loc[fallback] = pd.to_datetime(partition_dates.loc[fallback], format="%Y%m%d", errors="coerce")
    if timestamps.isna().any():
        raise ValueError("VNPT content rows need filename_date or a data_date partition")
    return timestamps


def _vnpt_content_sources(project_root: Path, domain: str) -> tuple[list[ContentSnapshot], pd.DataFrame, list[dict[str, str]]]:
    from recsys_vnpt.vnpt_reader import read_content_table

    source = source_root(project_root)
    snapshots: list[ContentSnapshot] = []
    family_tables = (
        ("vmp_content_movie_info_updated", "movie"),
        ("vmp_content_music_info_updated", "music"),
        # Phase 2 maps legacy content_clip_2 into VNPT's VOD table.
        ("vmp_content_vod_info_updated", "clip"),
    )
    for table, family in family_tables:
        if domain != "all" and family != domain:
            continue
        for chunk in read_content_table(source, table):
            frame = chunk.copy()
            source_files = frame["source_file"].astype("string") if "source_file" in frame else pd.Series(table, index=frame.index, dtype="string")
            partitions = frame["source_partition"] if "source_partition" in frame else pd.Series(pd.NA, index=frame.index)
            frame = frame.drop(columns=["source_file", "source_partition"], errors="ignore")
            filename_dates = frame["filename_date"] if "filename_date" in frame else pd.Series(pd.NA, index=frame.index)
            frame["_reader_timestamp"] = _reader_snapshot_timestamps(filename_dates, partitions)
            frame["_reader_source"] = source_files
            for (source_file, timestamp), rows in frame.groupby(
                ["_reader_source", "_reader_timestamp"], sort=False, dropna=False
            ):
                content = rows.drop(columns=["_reader_source", "_reader_timestamp", "filename_date"], errors="ignore").copy()
                content["content_family"] = family
                if "vod_code" in content and "VOD_CODE" not in content:
                    content["VOD_CODE"] = content["vod_code"]
                if "movie_cate_name" in content and "content_category_name" not in content:
                    content["content_category_name"] = content["movie_cate_name"]
                snapshots.append(ContentSnapshot(str(source_file), pd.Timestamp(timestamp), content))
    tombstones = pd.DataFrame(columns=["content_id"])
    return snapshots, tombstones, []


def _content_sources(project_root: Path, domain: str) -> tuple[list[ContentSnapshot], pd.DataFrame, list[dict[str, str]]]:
    if detect_data_format(source_root(project_root)) == "vnpt":
        return _vnpt_content_sources(project_root, domain)
    root = source_artifact_path("mytv_vmp_content", project_root=project_root)
    snapshots: list[ContentSnapshot] = []
    tombstones: list[pd.DataFrame] = []
    skipped: list[dict[str, str]] = []
    for path in sorted(root.rglob("*.json")):
        if "overall_content" in path.parts:
            continue
        try:
            display_path = path.relative_to(project_root).as_posix()
        except ValueError:
            display_path = path.relative_to(source_root(project_root)).as_posix()
        name = path.name.lower()
        try:
            frame = _json_frame(path)
        except Exception as exc:
            skipped.append({"path": display_path, "reason": str(exc)})
            continue
        columns = {column.lower(): column for column in frame.columns}
        if "deleted" in name and "content_id" in columns:
            deleted = frame[[columns["content_id"]]].rename(columns={columns["content_id"]: "content_id"})
            deleted["_source_timestamp"] = source_timestamp(path)
            tombstones.append(deleted)
            continue
        matched_family = None
        for family, pattern in (
            ("movie", "content_movie_2"),
            ("clip", "content_clip_2"),
            ("music", "music_video_2"),
        ):
            if name.startswith(pattern):
                matched_family = family
                break
        if matched_family is None:
            skipped.append(
                {"path": display_path, "reason": "unsupported_content_family"}
            )
            continue
        if domain != "all" and matched_family != domain:
            skipped.append(
                {"path": display_path, "reason": "outside_requested_domain"}
            )
            continue
        frame["content_family"] = matched_family
        snapshots.append(ContentSnapshot(display_path, source_timestamp(path), frame))
    tombstone_frame = pd.concat(tombstones, ignore_index=True) if tombstones else pd.DataFrame(columns=["content_id"])
    return snapshots, tombstone_frame, skipped


def _latest_json(directory: Path, name: str) -> Path:
    paths = sorted(directory.rglob(name))
    if not paths:
        raise FileNotFoundError(f"No {name} under {directory}")
    return paths[-1]


def _latest_vnpt_partition(root: Path, table: str, reader) -> pd.DataFrame:
    table_root = root / table
    partitions = sorted(
        (path for path in table_root.iterdir() if path.is_dir() and (path.name.startswith("data_date=") or path.name.startswith("data_month="))),
        key=lambda path: path.name,
        reverse=True,
    ) if table_root.is_dir() else []
    if not partitions:
        # Preserve behavior for non-partitioned deliveries.
        candidate_sets = [None]
    else:
        candidate_sets = [
            sorted(path for path in partition.rglob("*") if path.is_file() and path.suffix.lower() in {".deflate", ".parquet"})
            for partition in partitions
        ]
    for files in candidate_sets:
        if files is not None and not files:
            continue
        chunks = []
        for chunk in reader(root) if files is None else reader(root, files=files):
            if chunk.empty:
                continue
            if "source_partition" not in chunk:
                raise ValueError(f"VNPT reader did not return source_partition for {table}")
            chunks.append(chunk)
        if chunks:
            frame = pd.concat(chunks, ignore_index=True, sort=False)
            return frame.drop(columns=["source_file", "source_partition"], errors="ignore").reset_index(drop=True)
    raise FileNotFoundError(f"No rows for VNPT table {table} under {root}")


def _vnpt_table_files(root: Path, table: str) -> list[Path]:
    folder = root / table
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".deflate", ".parquet"}
    )


def _load_tags_content_tags_rules(project_root: Path, source_format: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if source_format == "legacy":
        tags_path = _latest_json(source_artifact_path("tags", project_root=project_root), "TAG.json")
        content_tags_path = _latest_json(source_artifact_path("content_tags", project_root=project_root), "CONTENT_TO_TAG.json")
        return (
            _json_frame(tags_path),
            _json_frame(content_tags_path),
            pd.read_parquet(rule_info_path(project_root)),
        )

    from recsys_vnpt.vnpt_reader import read_content_tags, read_rules, read_tags

    root = source_root(project_root)
    return (
        _latest_vnpt_partition(root, "tag_definitions", read_tags),
        _latest_vnpt_partition(root, "content_tags", read_content_tags),
        _latest_vnpt_partition(root, "recommend_rule_full_info", read_rules),
    )


def _parquet_columns(path: Path) -> list[str]:
    try:
        import pyarrow.parquet as pq

        return list(pq.ParquetFile(path).schema.names)
    except ImportError:
        return list(pd.read_parquet(path).columns)


def build_rule_membership_from_ids(
    content_tags: pd.DataFrame,
    rule_info: pd.DataFrame,
) -> pd.DataFrame:
    required = {"content_id", "tag_id"}
    if not required.issubset(content_tags) or not {"RULE_ID", "LIST_TAGS_ID"}.issubset(rule_info):
        raise ValueError("rule membership requires content/tag IDs and rule tag sets")
    inverted: dict[str, set[str]] = defaultdict(set)
    for row in content_tags[["content_id", "tag_id"]].drop_duplicates().itertuples(index=False):
        inverted[str(row.tag_id)].add(str(row.content_id))
    rows: list[dict[str, str]] = []
    for rule in rule_info[["RULE_ID", "LIST_TAGS_ID"]].drop_duplicates().itertuples(index=False):
        rule_id = str(rule.RULE_ID)
        required_tags = [tag.strip() for tag in str(rule.LIST_TAGS_ID).split(",") if tag.strip() and tag.strip() != "-1"]
        if not required_tags:
            continue
        pools = [inverted.get(tag, set()) for tag in required_tags]
        if not pools or any(not pool for pool in pools):
            continue
        content_ids = set.intersection(*pools)
        rows.extend({"content_id": content_id, "rule_id": rule_id} for content_id in content_ids)
    return pd.DataFrame(rows, columns=["content_id", "rule_id"]).drop_duplicates()


def _iter_duration_chunks(
    project_root: Path,
    max_rows: int | None = None,
    require_precise_create_date: bool = False,
    progress_callback: Callable[..., None] | None = None,
    selected_files: list[Path] | None = None,
):
    required = ["profile_id", "username", "content_id", "duration"]
    optional = [
        "member_id",
        "create_date",
        "filename_date",
        "uuid",
        "request_id",
        "recommendation",
        "refer_path",
        "date_time",
    ]
    remaining = max_rows
    source_base = source_root(project_root)
    if detect_data_format(source_base) == "vnpt":
        from recsys_vnpt.vnpt_reader import PREPARE_WATCH_COLUMNS, _data_files

        found = False
        source_files = selected_files if selected_files is not None else _data_files(source_base, "watch_history_v2")
        workers = min(
            max(1, int(os.environ.get("RECSYS_VNPT_PREPARE_WORKERS", "4"))),
            os.cpu_count() or 1,
            len(source_files),
        )
        if max_rows is None and source_files and all(path.suffix.lower() in {".deflate", ".parquet"} for path in source_files):
            work_root = Path(os.environ.get("RECSYS_VNPT_WORK_ROOT", str(source_base.parent / "work")))
            cache_root = work_root / "vnpt_cache" / "watch_history_v2"
            cache_root.mkdir(parents=True, exist_ok=True)
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    next_submit = 0
                    pending: list[tuple[Path, Any]] = []
                    for _ in range(min(workers, len(source_files))):
                        path = source_files[next_submit]
                        pending.append((path, pool.submit(_prepare_watch_file_cache, str(source_base), str(path), str(cache_root), require_precise_create_date)))
                        next_submit += 1
                    while pending:
                        path, future = pending.pop(0)
                        result = future.result()
                        if next_submit < len(source_files):
                            next_path = source_files[next_submit]
                            pending.append((next_path, pool.submit(_prepare_watch_file_cache, str(source_base), str(next_path), str(cache_root), require_precise_create_date)))
                            next_submit += 1
                        yield from _read_watch_cache(result, path, remaining, progress_callback)
                        if remaining is not None:
                            remaining -= min(int(result["rows"]), remaining)
                            if remaining <= 0:
                                break
            else:
                for path in source_files:
                    result = _prepare_watch_file_cache(str(source_base), str(path), str(cache_root), require_precise_create_date)
                    yield from _read_watch_cache(result, path, remaining, progress_callback)
                    if remaining is not None:
                        remaining -= min(int(result["rows"]), remaining)
                        if remaining <= 0:
                            break
            found = bool(source_files)
        else:
            if source_files and all(path.suffix.lower() == ".parquet" for path in source_files):
                import pyarrow.parquet as pq
                for path in source_files:
                    parquet = pq.ParquetFile(path)
                    available = list(parquet.schema_arrow.names)
                    missing = sorted(set(PREPARE_WATCH_COLUMNS[:5]) - set(available))
                    if missing:
                        raise ValueError(f"{path} is missing VNPT watch columns: {missing}")
                    selected = [name for name in PREPARE_WATCH_COLUMNS if name in available]
                    emitted = 0
                    for batch in parquet.iter_batches(batch_size=500_000, columns=selected):
                        chunk = batch.to_pandas()
                        if remaining is not None:
                            chunk = chunk.head(remaining)
                            remaining -= len(chunk)
                        if chunk.empty:
                            break
                        found = True
                        emitted += len(chunk)
                        source_partition = next((part for part in path.parts if part.startswith(("data_date=", "data_month="))), None)
                        _notify_progress(progress_callback, "duration_chunk", file=path.name, source_file=path.resolve().as_posix(), source_partition=source_partition, rows=emitted, chunk_rows=len(chunk), format="vnpt")
                        yield _normalize_duration_chunk(chunk, require_precise_create_date=require_precise_create_date)
                        if remaining is not None and remaining <= 0:
                            break
                    if remaining is not None and remaining <= 0:
                        break
            else:
                from recsys_vnpt.vnpt_reader import read_watch_history
                deflate_files = [path for path in source_files if path.suffix.lower() == ".deflate"]
                for chunk in read_watch_history(source_base, chunk_size=500_000, projection=PREPARE_WATCH_COLUMNS, files=deflate_files):
                    if remaining is not None and remaining <= 0:
                        break
                    if remaining is not None:
                        chunk = chunk.head(remaining)
                        remaining -= len(chunk)
                    if chunk.empty:
                        continue
                    found = True
                    source_name = str(chunk["source_file"].iloc[0]) if "source_file" in chunk else "watch_history_v2"
                    _notify_progress(progress_callback, "duration_chunk", file=source_name, source_file=source_name, source_partition=chunk["source_partition"].iloc[0] if "source_partition" in chunk else None, rows=len(chunk), chunk_rows=len(chunk), format="vnpt")
                    yield _normalize_duration_chunk(chunk.drop(columns=["source_file", "source_partition"], errors="ignore"), require_precise_create_date=require_precise_create_date)
        if not found:
            raise FileNotFoundError(f"No watch history rows under VNPT source: {source_base}")
        return

    duration_root = source_artifact_path("duration", project_root=project_root)
    found = False
    for path in sorted(duration_root.glob("*.csv")):
        found = True
        _notify_progress(progress_callback, "duration_read", status="started", file=path.name, format="csv")
        available = list(pd.read_csv(path, nrows=0).columns)
        missing = sorted(set(required) - set(available))
        if missing:
            raise ValueError(f"{path} is missing duration columns: {missing}")
        selected = required + [column for column in optional if column in available]
        file_rows = 0
        for chunk in pd.read_csv(path, usecols=selected, chunksize=500_000, low_memory=False):
            if remaining is not None:
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            if not chunk.empty:
                file_rows += len(chunk)
                _notify_progress(progress_callback, "duration_chunk", file=path.name, rows=file_rows, chunk_rows=len(chunk))
                yield _normalize_duration_chunk(chunk, require_precise_create_date=require_precise_create_date)
            if remaining is not None and remaining <= 0:
                break
        _notify_progress(progress_callback, "duration_read", status="completed", file=path.name, rows=file_rows)
        if remaining is not None and remaining <= 0:
            break
    if remaining is None or remaining > 0:
        for path in sorted(duration_root.glob("*.parquet")):
            found = True
            _notify_progress(progress_callback, "duration_read", status="started", file=path.name, format="parquet")
            available = _parquet_columns(path)
            missing = sorted(set(required) - set(available))
            if missing:
                raise ValueError(f"{path} is missing duration columns: {missing}")
            if require_precise_create_date:
                try:
                    import pyarrow.parquet as pq
                    field = pq.ParquetFile(path).schema_arrow.field("create_date")
                    import pyarrow.types as pa_types
                    if not (pa_types.is_timestamp(field.type) or pa_types.is_string(field.type) or pa_types.is_large_string(field.type)):
                        raise ValueError(f"{path} create_date must retain timestamp precision")
                except ImportError:
                    pass
            selected = required + [column for column in optional if column in available]
            frame = pd.read_parquet(path, columns=selected)
            if remaining is not None:
                frame = frame.head(remaining)
                remaining -= len(frame)
            if not frame.empty:
                _notify_progress(progress_callback, "duration_chunk", file=path.name, rows=len(frame), chunk_rows=len(frame))
                yield _normalize_duration_chunk(frame, require_precise_create_date=require_precise_create_date)
            _notify_progress(progress_callback, "duration_read", status="completed", file=path.name, rows=len(frame))
            if remaining is not None and remaining <= 0:
                break
    if not found:
        raise FileNotFoundError("No duration CSV or parquet sources")


def _normalize_duration_chunk(frame: pd.DataFrame, require_precise_create_date: bool = False) -> pd.DataFrame:
    output = frame.copy()
    if "member_id" not in output:
        output["member_id"] = pd.NA
    if require_precise_create_date:
        if "create_date" not in output:
            raise ValueError("temporal evaluation requires precise create_date; filename_date fallback is disabled")
        values = output["create_date"].dropna()
        if values.empty:
            raise ValueError("temporal evaluation requires non-empty precise create_date values")
        text_values = values.astype("string")
        precise = text_values.str.contains(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}", regex=True)
        if not bool(precise.all()) and not pd.api.types.is_datetime64_any_dtype(values.dtype):
            raise ValueError("temporal evaluation requires create_date values with hour and minute precision")
    if "create_date" not in output:
        if "filename_date" not in output:
            raise ValueError("Duration data require create_date or filename_date for temporal evaluation")
        output["create_date"] = pd.to_datetime(output["filename_date"].astype("string"), format="%Y%m%d", errors="coerce")
    output["create_date"] = pd.to_datetime(output["create_date"], errors="coerce")
    if "date_time" not in output:
        output["date_time"] = pd.NaT
    output["date_time"] = pd.to_datetime(output["date_time"], errors="coerce")
    output["duration"] = pd.to_numeric(output["duration"], errors="coerce").fillna(0.0)
    for column in ("profile_id", "content_id", "member_id"):
        output[column] = normalize_identifier(output[column])
    output["username"] = output["username"].astype("string").str.strip()
    for column in (
        "uuid",
        "request_id",
        "recommendation",
        "refer_path",
        "filename_date",
    ):
        if column not in output:
            output[column] = pd.Series(pd.NA, index=output.index, dtype="string")
        else:
            output[column] = output[column].astype("string").str.strip()
    return output


def _read_duration(project_root: Path, max_rows: int | None = None) -> pd.DataFrame:
    frames = list(_iter_duration_chunks(project_root, max_rows))
    if not frames:
        raise FileNotFoundError("No duration CSV or parquet sources")
    return pd.concat(frames, ignore_index=True)


def compare_watch_file_state(
    previous: list[dict[str, Any]] | None,
    current: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Classify selected raw files against the last READY prepare manifest."""
    old = {
        str(row.get("relative")): (row.get("size"), row.get("mtime_ns"))
        for row in (previous or [])
    }
    new = {
        str(row.get("relative")): (row.get("size"), row.get("mtime_ns"))
        for row in current
    }
    return {
        "new_files": sorted(set(new) - set(old)),
        "changed_files": sorted(
            name for name in set(new) & set(old) if new[name] != old[name]
        ),
        "expired_files": sorted(set(old) - set(new)),
        "unchanged_files": sorted(
            name for name in set(new) & set(old) if new[name] == old[name]
        ),
    }


def _prepare_watch_file_cache(source_root_text: str, source_path_text: str, cache_root_text: str, require_precise: bool) -> dict[str, Any]:
    """Spawn-safe per-file parser; publish cache only after every parquet part succeeds."""
    from recsys_vnpt.vnpt_reader import PREPARE_WATCH_COLUMNS, read_watch_history

    source_root_path, source_path, cache_root = Path(source_root_text), Path(source_path_text), Path(cache_root_text)
    header = source_path.parent / "_header.csv"
    source_stat = source_path.stat()
    header_stat = header.stat() if header.is_file() else None
    identity = {
        "source_root": source_root_path.resolve().as_posix(),
        "relative": source_path.relative_to(source_root_path).as_posix(),
        "size": source_stat.st_size, "mtime_ns": source_stat.st_mtime_ns,
        "header_size": header_stat.st_size if header_stat else None,
        "header_mtime_ns": header_stat.st_mtime_ns if header_stat else None,
        "parser": VNPT_WATCH_CACHE_VERSION, "require_precise_create_date": bool(require_precise),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:32]
    target = cache_root / key
    cache_root.mkdir(parents=True, exist_ok=True)
    marker = target / "success.json"
    def read_complete_cache() -> dict[str, Any] | None:
        if not marker.is_file():
            return None
        try:
            cached = json.loads(marker.read_text(encoding="utf-8"))
            parts = [target / name for name in [*cached["parts"], cached["mapping_counts"]]]
            if cached.get("identity") == identity and all(part.is_file() for part in parts):
                return {"directory": str(target), "parts": cached["parts"], "rows": int(cached["rows"]), "cache_hit": True}
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return None
    cached_result = read_complete_cache()
    if cached_result is not None:
        return cached_result
    staging = cache_root / f".{os.getpid()}.tmp"
    staging.mkdir(parents=True, exist_ok=False)
    part_names: list[str] = []
    rows = 0
    raw_counts: list[pd.DataFrame] = []
    username_counts: list[pd.DataFrame] = []
    member_counts: list[pd.DataFrame] = []
    try:
        if source_path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise RuntimeError("Parquet VNPT watch input requires pyarrow") from exc
            parquet = pq.ParquetFile(source_path)
            available = list(parquet.schema_arrow.names)
            missing = sorted(set(PREPARE_WATCH_COLUMNS[:5]) - set(available))
            if missing:
                raise ValueError(f"{source_path} is missing VNPT watch columns: {missing}")
            selected = [name for name in PREPARE_WATCH_COLUMNS if name in available]
            source_chunks = (batch.to_pandas() for batch in parquet.iter_batches(batch_size=500_000, columns=selected))
        else:
            source_chunks = read_watch_history(source_root_path, chunk_size=500_000, projection=PREPARE_WATCH_COLUMNS, files=[source_path])
        for idx, frame in enumerate(source_chunks):
            frame = _normalize_duration_chunk(frame.drop(columns=["source_file", "source_partition"], errors="ignore"), require_precise_create_date=require_precise)
            raw_counts.append(frame[["profile_id", "username"]].dropna().groupby(["profile_id", "username"], as_index=False).size().rename(columns={"size": "mapping_interactions"}))
            folded = frame[["profile_id", "username"]].copy()
            folded["username"] = normalize_username(folded["username"])
            username_counts.append(folded.dropna().groupby(["profile_id", "username"], as_index=False).size().rename(columns={"size": "mapping_interactions"}))
            members = frame[["profile_id", "member_id"]].dropna().copy()
            members["member_id"] = members["member_id"].astype("string").str.strip()
            members = members[members["member_id"].ne("") & members["member_id"].ne("0")]
            member_counts.append(members.groupby(["profile_id", "member_id"], as_index=False).size().rename(columns={"size": "mapping_interactions"}))
            name = f"part_{idx:05d}.parquet"
            frame.to_parquet(staging / name, index=False)
            part_names.append(name)
            rows += len(frame)
        tagged_counts = []
        for kind, frames, account_col in (("raw_username", raw_counts, "username"), ("username", username_counts, "username"), ("member", member_counts, "member_id")):
            pairs = _combine_pair_counts(frames, account_col)
            pairs = pairs.rename(columns={account_col: "account_id"})
            pairs["kind"] = kind
            tagged_counts.append(pairs)
        mapping_path = "mapping_counts.parquet"
        pd.concat(tagged_counts, ignore_index=True).to_parquet(staging / mapping_path, index=False)
        (staging / "success.json").write_text(json.dumps({"identity": identity, "parts": part_names, "mapping_counts": mapping_path, "rows": rows}, sort_keys=True), encoding="utf-8")
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            if target.exists():
                raise OSError(f"Could not replace invalid VNPT watch cache: {target}")
        for attempt in range(5):
            try:
                staging.replace(target)
                break
            except PermissionError:
                # Cloud-synced Windows folders can briefly hold a just-written
                # parquet or directory handle. Retry atomic publication only.
                cached_result = read_complete_cache()
                if cached_result is not None:
                    shutil.rmtree(staging, ignore_errors=True)
                    return cached_result
                if attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
        return {"directory": str(target), "parts": part_names, "rows": rows, "cache_hit": False}
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _read_watch_cache(result: dict[str, Any], source_path: Path, max_rows: int | None, progress_callback) -> Iterable[pd.DataFrame]:
    emitted = 0
    source_partition = next((part for part in source_path.parts if part.startswith(("data_date=", "data_month="))), None)
    mapping_counts = pd.read_parquet(Path(result["directory"]) / "mapping_counts.parquet") if max_rows is None else None
    for index, part in enumerate(result["parts"]):
        frame = pd.read_parquet(Path(result["directory"]) / part)
        if max_rows is not None:
            frame = frame.head(max(0, max_rows - emitted))
        if frame.empty:
            continue
        if index == 0 and mapping_counts is not None:
            frame.attrs["vnpt_mapping_counts"] = mapping_counts
        frame.attrs["vnpt_source_file"] = source_path.resolve().as_posix()
        emitted += len(frame)
        _notify_progress(progress_callback, "duration_chunk", file=source_path.name, source_file=source_path.resolve().as_posix(), source_partition=source_partition, rows=emitted, chunk_rows=len(frame), format="vnpt", cache="hit" if result["cache_hit"] else "miss")
        yield frame


@dataclass(frozen=True)
class StreamedDuration:
    interaction_rows: int
    interaction_columns: tuple[str, ...]
    interaction_parts: int
    raw_username_counts: pd.DataFrame
    username_counts: pd.DataFrame
    member_counts: pd.DataFrame
    watch_read_plan: dict[str, Any] | None = None


def _combine_pair_counts(
    frames: list[pd.DataFrame],
    account_col: str,
) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(
            columns=["profile_id", account_col, "mapping_interactions"]
        )
    return (
        pd.concat(frames, ignore_index=True)
        .groupby(["profile_id", account_col], as_index=False, dropna=False)[
            "mapping_interactions"
        ]
        .sum()
    )


def _stream_duration_dataset(
    project_root: Path,
    interactions_path: Path,
    date_partition_path: Path,
    require_precise_create_date: bool = False,
    progress_callback: Callable[..., None] | None = None,
) -> StreamedDuration:
    staging_token = f"{os.getpid()}_{time.time_ns()}"
    temp_interactions = interactions_path.with_name(
        f".{interactions_path.name}.{staging_token}.tmp"
    )
    temp_dates = date_partition_path.with_name(
        f".{date_partition_path.name}.{staging_token}.tmp"
    )
    for path in (temp_interactions, temp_dates):
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        path.mkdir(parents=True, exist_ok=True)

    raw_counts: list[pd.DataFrame] = []
    username_counts: list[pd.DataFrame] = []
    member_counts: list[pd.DataFrame] = []
    rows = 0
    columns: tuple[str, ...] = ()
    dates: set[str] = set()
    source_base = source_root(project_root)
    source_format = detect_data_format(source_base)
    selected_files = None
    recent_start = recent_end = None
    read_plan_summary = None
    coverage_start = coverage_end = None
    file_cache_stats = {"raw_files_parsed": set(), "normalized_cache_files_reused": set()}
    state_root_text = os.environ.get("RECSYS_VNPT_PREPARE_STATE_ROOT")
    state_root = Path(state_root_text) if state_root_text else interactions_path.parent
    previous_state_path = state_root / "incremental_prepare_state.json"
    try:
        previous_state = json.loads(previous_state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        previous_state = None
    source_file_records: list[dict[str, Any]] = []
    source_rows_by_file: dict[str, int] = {}
    prepared_rows_by_file: dict[str, int] = {}
    file_changes: dict[str, list[str]] = {
        "new_files": [], "changed_files": [], "expired_files": [], "unchanged_files": []
    }
    if source_format == "vnpt":
        from recsys_vnpt.watch_partition_selector import select_watch_files
        mode = os.environ.get("RECSYS_VNPT_WATCH_MODE", "full")
        cutoff_text = os.environ.get("RECSYS_VNPT_DATA_END_AT")
        if cutoff_text:
            from recsys_vnpt.canonical import normalize_data_end_at
            cutoff = normalize_data_end_at(cutoff_text).to_pydatetime()
        else:
            cutoff = None
        history_hours_text = os.environ.get("RECSYS_VNPT_PREPARE_HISTORY_HOURS", "")
        temporal_history_hours_text = os.environ.get("RECSYS_VNPT_TEMPORAL_HISTORY_HOURS", "")
        feature_warmup_hours_text = os.environ.get("RECSYS_VNPT_PREPARE_FEATURE_WARMUP_HOURS", "0")
        lookback_days_text = os.environ.get("RECSYS_VNPT_WATCH_LOOKBACK_DAYS", "")
        history_hours = int(history_hours_text) if history_hours_text else None
        temporal_history_hours = int(temporal_history_hours_text) if temporal_history_hours_text else None
        feature_warmup_hours = int(feature_warmup_hours_text) if feature_warmup_hours_text else 0
        lookback = int(lookback_days_text) if lookback_days_text else None
        late_days = int(os.environ.get("RECSYS_VNPT_PARTITION_LATE_DAYS", "1"))
        plan = select_watch_files(
            source_base / "watch_history_v2", mode=mode, cutoff=cutoff,
            lookback_days=lookback, lookback_hours=history_hours, late_days=late_days,
            reject_unknown=history_hours is not None,
        )
        selected_files = list(plan.selected_files)
        for path in selected_files:
            stat = path.stat()
            source_file_records.append({
                "relative": path.relative_to(source_base).as_posix(),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        file_changes = compare_watch_file_state(
            (previous_state or {}).get("files"), source_file_records
        )
        new_files = file_changes["new_files"]
        changed_files = file_changes["changed_files"]
        expired_files = file_changes["expired_files"]
        recent_end = pd.Timestamp(cutoff) if cutoff is not None else None
        effective_history = (
            pd.Timedelta(hours=history_hours)
            if history_hours is not None
            else pd.Timedelta(days=lookback)
            if lookback is not None
            else None
        )
        recent_start = recent_end - effective_history if mode in {"recent", "reverse"} and recent_end is not None and effective_history is not None else None
        read_plan_summary = {
            "mode": mode,
            "discovered_files": len(plan.discovered_files),
            "selected_files": len(plan.selected_files),
            "skipped_files": len(plan.skipped_files),
            "selected_partitions": list(plan.selected_partitions),
            "unknown_partition_files": [str(path) for path in plan.unknown_partition_files],
            "effective_data_end_at": cutoff.isoformat() if cutoff else None,
            "event_time_start": recent_start.isoformat() if recent_start is not None else None,
            "event_time_end": recent_end.isoformat() if recent_end is not None else None,
            "partition_late_days": late_days,
            "required_history_hours": history_hours,
            "temporal_required_history_hours": temporal_history_hours,
            "feature_warmup_hours": feature_warmup_hours,
            "history_extension_reason": (
                "configured_feature_warmup" if feature_warmup_hours > 0
                else "explicit_recent_lookback" if lookback is not None
                else "temporal_windows_only"
            ),
            "new_files": new_files,
            "changed_files": changed_files,
            "expired_files": expired_files,
            "unchanged_files": file_changes["unchanged_files"],
            "incremental_fallback_reason": (
                "no_successful_prepare_state" if previous_state is None
                else "full_mode_rebuild" if mode == "full"
                else None
            ),
        }
        _notify_progress(
            progress_callback, "watch_read_plan", mode=mode,
            discovered_files=len(plan.discovered_files), selected_files=len(plan.selected_files),
            skipped_files=len(plan.skipped_files), selected_partitions=list(plan.selected_partitions),
            unknown_partition_files=[str(path) for path in plan.unknown_partition_files],
            effective_data_end_at=cutoff.isoformat() if cutoff else None,
            event_time_start=recent_start.isoformat() if recent_start is not None else None,
            event_time_end=recent_end.isoformat() if recent_end is not None else None,
            partition_late_days=late_days,
            required_history_hours=history_hours,
            temporal_required_history_hours=temporal_history_hours,
            feature_warmup_hours=feature_warmup_hours,
            history_extension_reason=read_plan_summary["history_extension_reason"],
            new_files=len(new_files), changed_files=len(changed_files),
            expired_files=len(expired_files),
            incremental_fallback_reason=read_plan_summary["incremental_fallback_reason"],
        )
    def track_reader_progress(event: str, **fields: Any) -> None:
        if event == "duration_chunk":
            file_name = str(fields.get("source_file", fields.get("file", "")))
            target = "normalized_cache_files_reused" if fields.get("cache") == "hit" else "raw_files_parsed"
            file_cache_stats[target].add(file_name)
            if file_name:
                try:
                    relative = Path(file_name).resolve().relative_to(source_base.resolve()).as_posix()
                except (OSError, ValueError):
                    relative = file_name
                source_rows_by_file[relative] = source_rows_by_file.get(relative, 0) + int(fields.get("chunk_rows", 0))
        _notify_progress(progress_callback, event, **fields)
    try:
        for part_index, raw_chunk in enumerate(
            _iter_duration_chunks(
                project_root,
                max_rows=None,
                require_precise_create_date=require_precise_create_date,
                progress_callback=track_reader_progress,
                selected_files=selected_files,
            )
        ):
            cached_pairs = raw_chunk.attrs.pop("vnpt_mapping_counts", None)
            source_file_text = raw_chunk.attrs.pop("vnpt_source_file", None)
            chunk = raw_chunk.copy()
            # attrs carried the per-file sidecar between reader and aggregator;
            # it is transient metadata and must not be embedded in canonical parquet.
            chunk.attrs.pop("vnpt_mapping_counts", None)
            if recent_start is not None or recent_end is not None:
                event_time = pd.to_datetime(chunk.get("create_date"), errors="coerce")
                before_filter_rows = len(chunk)
                valid = event_time.notna()
                if recent_start is not None:
                    valid &= event_time.ge(recent_start)
                if recent_end is not None:
                    valid &= event_time.le(recent_end)
                chunk = chunk.loc[valid].copy()
                cached_pairs = None
                filtered_rows = before_filter_rows - len(chunk)
                if filtered_rows:
                    _notify_progress(progress_callback, "watch_event_time_filtered", rows=filtered_rows)
            if source_file_text:
                try:
                    relative = Path(source_file_text).resolve().relative_to(source_base.resolve()).as_posix()
                except (OSError, ValueError):
                    relative = source_file_text
                prepared_rows_by_file[relative] = prepared_rows_by_file.get(relative, 0) + len(chunk)
                if chunk.empty:
                    continue
            event_times = pd.to_datetime(chunk.get("create_date"), errors="coerce").dropna()
            if not event_times.empty:
                chunk_start, chunk_end = event_times.min(), event_times.max()
                coverage_start = chunk_start if coverage_start is None else min(coverage_start, chunk_start)
                coverage_end = chunk_end if coverage_end is None else max(coverage_end, chunk_end)
            if cached_pairs is not None:
                for kind, target, account_col in (("raw_username", raw_counts, "username"), ("username", username_counts, "username"), ("member", member_counts, "member_id")):
                    pairs = cached_pairs.loc[cached_pairs["kind"].eq(kind), ["profile_id", "account_id", "mapping_interactions"]].rename(columns={"account_id": account_col})
                    target.append(pairs)
            else:
                raw_counts.append(
                    chunk[["profile_id", "username"]].dropna().groupby(["profile_id", "username"], as_index=False).size().rename(columns={"size": "mapping_interactions"})
                )
                username_counts.append(
                    chunk[["profile_id", "username"]].dropna().groupby(["profile_id", "username"], as_index=False).size().rename(columns={"size": "mapping_interactions"})
                )
                valid_member = chunk[["profile_id", "member_id"]].dropna().copy()
                valid_member["member_id"] = valid_member["member_id"].astype("string").str.strip()
                valid_member = valid_member[valid_member["member_id"].ne("") & valid_member["member_id"].ne("0")]
                if not valid_member.empty:
                    member_counts.append(valid_member.groupby(["profile_id", "member_id"], as_index=False).size().rename(columns={"size": "mapping_interactions"}))
            chunk["username"] = normalize_username(chunk["username"])

            chunk.to_parquet(
                temp_interactions / f"part-{part_index:05d}.parquet",
                index=False,
            )
            partition_dates = pd.to_datetime(
                chunk["create_date"], errors="coerce"
            ).dt.strftime("%Y-%m-%d")
            for date, date_rows in chunk.assign(
                _partition_date=partition_dates
            ).dropna(subset=["_partition_date"]).groupby(
                "_partition_date", sort=True
            ):
                date = str(date)
                dates.add(date)
                directory = temp_dates / f"event_date={date}"
                directory.mkdir(parents=True, exist_ok=True)
                date_rows.drop(columns="_partition_date").to_parquet(
                    directory / f"part-{part_index:05d}.parquet",
                    index=False,
                )
            rows += len(chunk)
            _notify_progress(
                progress_callback,
                "duration_canonicalized",
                rows=rows,
                chunk_rows=len(chunk),
                parts=part_index + 1,
            )
            columns = tuple(map(str, chunk.columns))

        if rows == 0:
            raise FileNotFoundError("No duration rows were read")
        replacements = ((temp_interactions, interactions_path), (temp_dates, date_partition_path))
        backups: list[tuple[Path, Path]] = []
        published: list[Path] = []
        try:
            for _, target in replacements:
                if target.exists():
                    backup = target.with_name(f".{target.name}.{staging_token}.previous")
                    target.replace(backup)
                    backups.append((backup, target))
            for staged, target in replacements:
                staged.replace(target)
                published.append(target)
        except Exception:
            for target in published:
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists():
                    target.unlink()
            for backup, target in backups:
                if backup.exists() and not target.exists():
                    backup.replace(target)
            raise
        for backup, _ in backups:
            if backup.is_dir():
                shutil.rmtree(backup, ignore_errors=True)
            elif backup.exists():
                backup.unlink()
    except Exception:
        for path in (temp_interactions, temp_dates):
            if path.exists():
                shutil.rmtree(path)
        raise

    for record in source_file_records:
        record["rows"] = int(prepared_rows_by_file.get(record["relative"], 0))
        record["raw_rows"] = int(source_rows_by_file.get(record["relative"], 0))
    previous_record_rows = {
        str(record.get("relative")): int(record.get("rows", 0) or 0)
        for record in (previous_state or {}).get("files", [])
    }
    current_record_rows = {record["relative"]: record["rows"] for record in source_file_records}
    incremental_row_counts = {
        "new_rows": sum(current_record_rows.get(name, 0) for name in file_changes.get("new_files", [])),
        "changed_rows": sum(current_record_rows.get(name, 0) for name in file_changes.get("changed_files", [])),
        "expired_rows": sum(previous_record_rows.get(name, 0) for name in file_changes.get("expired_files", [])),
    }
    return StreamedDuration(
        interaction_rows=rows,
        interaction_columns=columns,
        interaction_parts=len(dates),
        raw_username_counts=_combine_pair_counts(raw_counts, "username"),
        username_counts=_combine_pair_counts(username_counts, "username"),
        member_counts=_combine_pair_counts(member_counts, "member_id"),
        watch_read_plan={
            **(read_plan_summary or {}),
            "actual_rows": rows,
            "actual_event_time_start": coverage_start.isoformat() if coverage_start is not None else None,
            "actual_event_time_end": coverage_end.isoformat() if coverage_end is not None else None,
            "raw_files_parsed": len(file_cache_stats["raw_files_parsed"]),
            "normalized_cache_files_reused": len(file_cache_stats["normalized_cache_files_reused"]),
            "new_files": len((read_plan_summary or {}).get("new_files", [])),
            "changed_files": len((read_plan_summary or {}).get("changed_files", [])),
            "expired_files": len((read_plan_summary or {}).get("expired_files", [])),
            "new_rows": incremental_row_counts["new_rows"],
            "changed_rows": incremental_row_counts["changed_rows"],
            "expired_rows": incremental_row_counts["expired_rows"],
            "late_changed_files": len((read_plan_summary or {}).get("changed_files", [])),
            "incremental_fallback_reason": (read_plan_summary or {}).get("incremental_fallback_reason"),
            "source_files": source_file_records,
        } if read_plan_summary is not None else None,
    )


def _mapping_from_pair_counts(
    pair_counts: pd.DataFrame,
    account_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    required = {"profile_id", account_col, "mapping_interactions"}
    if not required.issubset(pair_counts):
        raise ValueError(f"pair counts are missing {sorted(required - set(pair_counts))}")
    pairs = pair_counts.dropna(subset=["profile_id", account_col]).copy()
    pairs["profile_id"] = normalize_identifier(pairs["profile_id"])
    pairs[account_col] = normalize_identifier(pairs[account_col])
    pairs = pairs[
        pairs["profile_id"].ne("") & pairs[account_col].ne("")
    ]
    pairs = (
        pairs.groupby(["profile_id", account_col], as_index=False)[
            "mapping_interactions"
        ]
        .sum()
        .sort_values(
            ["profile_id", "mapping_interactions", account_col],
            ascending=[True, False, True],
            kind="stable",
        )
    )
    by_profile = pairs.groupby("profile_id")[account_col].nunique()
    by_account = pairs.groupby(account_col)["profile_id"].nunique()
    conflicts = pd.concat(
        [
            pairs[pairs["profile_id"].isin(by_profile[by_profile > 1].index)].assign(
                conflict="profile_to_accounts"
            ),
            pairs[pairs[account_col].isin(by_account[by_account > 1].index)].assign(
                conflict="account_to_profiles"
            ),
        ],
        ignore_index=True,
    ).drop_duplicates()
    mapping = pairs.drop_duplicates("profile_id", keep="first").reset_index(
        drop=True
    )
    metrics = {
        "unique_pairs": int(len(pairs)),
        "profiles": int(pairs["profile_id"].nunique()),
        "accounts": int(pairs[account_col].nunique()),
        "profiles_with_multiple_accounts": int((by_profile > 1).sum()),
        "accounts_with_multiple_profiles": int((by_account > 1).sum()),
    }
    return mapping, conflicts, metrics


def _write_behavior_parts(
    project_root: Path,
    output_dir: Path,
    max_rows: int | None,
) -> tuple[list[Path], dict[str, int]]:
    source_paths = sorted(source_artifact_path("behavior", project_root=project_root).glob("*.csv"))
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("part_*.parquet"):
        stale.unlink()
    remaining = max_rows
    output_paths: list[Path] = []
    source_rows = canonical_rows = quarantine_rows = 0
    part_index = 0
    desired = {"profile_id", "user_name", "username", "content_id", "action", "duration", "create_date"}
    for source in source_paths:
        available = list(pd.read_csv(source, nrows=0).columns)
        usecols = [column for column in available if column in desired]
        for chunk in pd.read_csv(source, usecols=usecols, chunksize=500_000, low_memory=False):
            if remaining is not None:
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            result = canonicalize_behavior_events(chunk)
            source_rows += len(chunk)
            canonical_rows += len(result.frame)
            quarantine_rows += len(result.quarantine)
            if not result.frame.empty:
                path = output_dir / f"part_{part_index:05d}.parquet"
                result.frame.to_parquet(path, index=False)
                output_paths.append(path)
                part_index += 1
            if remaining is not None and remaining <= 0:
                break
        if remaining is not None and remaining <= 0:
            break
    return output_paths, {
        "behavior_source_rows": source_rows,
        "behavior_canonical_rows": canonical_rows,
        "behavior_quarantine_rows": quarantine_rows,
        "behavior_parts": len(output_paths),
    }


def _canonical_output_paths(output: Path) -> dict[str, Path]:
    return {
        "users": output / "users.parquet",
        "interactions": output / "interactions.parquet",
        "profile_mapping": output / "profile_mapping.parquet",
        "contents": output / "contents.parquet",
        "content_versions": output / "content_versions.parquet",
        "content_tags": output / "content_tags.parquet",
        "membership": output / "content_rule_membership.parquet",
        "playback_events": output / "playback_events.parquet",
        "sessions": output / "sessions.parquet",
        "label_contract": output / "label_contract_v4.json",
        "label_metrics": output / "label_metrics.json",
    }


def _canonical_partition_cache_ready(output: Path) -> bool:
    """Check shard names written by canonical Prepare for both datasets."""
    playback_ready = any(
        (output / "playback_events_by_date").glob("event_date=*/part-*.parquet")
    )
    interaction_ready = any(
        (output / "interactions_by_date").glob("event_date=*/part-*.parquet")
    )
    return playback_ready and interaction_ready


def _read_canonical_interactions(
    path: Path,
    content_ids: set[str] | None = None,
    columns: list[str] | None = None,
    data_end_at: str | pd.Timestamp | None = None,
    progress_callback=None,
    data_start_at: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Read a canonical file/dataset with lazy catalog filtering for full runs."""
    if data_end_at is None:
        configured_cutoff = os.environ.get("RECSYS_VNPT_DATA_END_AT")
        data_end_at = pd.Timestamp(configured_cutoff) if configured_cutoff else None
    if data_end_at is not None:
        cutoff = normalize_data_end_at(data_end_at)
        assert cutoff is not None
        lower = normalize_data_end_at(data_start_at) if data_start_at is not None else None
        partitions = path.parent / "interactions_by_date"
        if any(partitions.glob("event_date=*/part-*.parquet")):
            return read_partitioned_interactions_until(
                partitions,
                cutoff,
                start=lower,
                content_ids=content_ids,
                columns=columns,
                progress_callback=progress_callback,
            )
        if not path.exists():
            raise FileNotFoundError(f"Missing canonical interactions at {path}")
        import polars as pl

        scan = pl.scan_parquet(str(path / "*.parquet") if path.is_dir() else str(path))
        available = set(scan.collect_schema().names())
        if "create_date" not in available:
            raise ValueError(f"canonical interactions at {path} are missing create_date")
        scan = scan.filter(pl.col("create_date") <= pl.lit(cutoff.to_pydatetime()))
        if lower is not None:
            scan = scan.filter(pl.col("create_date") > pl.lit(lower.to_pydatetime()))
        if content_ids is not None and "content_id" in available:
            scan = scan.filter(
                pl.col("content_id").cast(pl.String).is_in(sorted(map(str, content_ids)))
            )
        selected = (
            [column for column in columns if column in available]
            if columns is not None else sorted(available)
        )
        frame = scan.select(selected).collect(engine="streaming").to_pandas()
        if "create_date" in frame:
            frame["create_date"] = pd.to_datetime(frame["create_date"], errors="coerce")
        if progress_callback:
            progress_callback(
                "interaction_parquet_read",
                source=str(path),
                start=lower.isoformat() if lower is not None else None,
                cutoff=cutoff.isoformat(),
                rows_read=len(frame),
            )
        return frame.reset_index(drop=True)
    if data_start_at is not None:
        raise ValueError("data_start_at requires data_end_at")
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical interactions at {path}")
    if path.is_dir():
        import polars as pl

        scan = pl.scan_parquet(str(path / "*.parquet"))
        available = set(scan.collect_schema().names())
        selected = (
            [column for column in columns if column in available]
            if columns is not None
            else sorted(available)
        )
        if content_ids is not None:
            scan = scan.filter(
                pl.col("content_id").cast(pl.String).is_in(
                    sorted(map(str, content_ids))
                )
            )
        frame = scan.select(selected).collect(engine="streaming").to_pandas()
    else:
        frame = pd.read_parquet(path, columns=columns)
        if content_ids is not None:
            frame = frame[
                frame["content_id"].astype(str).isin(set(map(str, content_ids)))
            ]
    if "create_date" in frame:
        frame["create_date"] = pd.to_datetime(
            frame["create_date"], errors="coerce"
        )
    return frame.reset_index(drop=True)


def _interaction_catalog_audit(
    path: Path | pd.DataFrame,
    eligible_content_ids: set[str],
    version_content_ids: set[str],
    progress_callback=None,
    playback_columns: list[str] | None = None,
) -> dict[str, Any] | tuple[dict[str, Any], pd.DataFrame]:
    """Explain interaction scope filtering without treating exclusions as errors."""
    in_memory = isinstance(path, pd.DataFrame)
    files = [path] if in_memory else sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    _notify_progress(progress_callback, "interaction_catalog_audit", status="started", parts=len(files))
    class_names = ("eligible", "historical_version_only", "unknown")
    rows = {name: 0 for name in class_names}
    distinct = {name: set() for name in class_names}
    profiles = {name: set() for name in class_names}
    channel_hints = {name: 0 for name in class_names}
    missing_refer_path = {name: 0 for name in class_names}
    total_rows = 0
    missing_date_time_rows = 0
    duration_over_six_hours = 0
    duration_over_day = 0
    maximum_duration = 0.0
    channel_pattern = r"channel|kenh|truyen_hinh"
    playback_frames: list[pd.DataFrame] = []
    playback_selected = list(dict.fromkeys([*(playback_columns or []), "create_date", "content_id"]))
    source_columns = dict.fromkeys(("content_id", "profile_id", "refer_path", "date_time", "duration", *(playback_columns or ()), "create_date"))
    batch_iterator = None
    if in_memory:
        batch_iterator = iter((path,))
    elif path.is_dir():
        import pyarrow.dataset as ds

        dataset = ds.dataset(str(path), format="parquet")
        available = set(dataset.schema.names)
        selected = [column for column in source_columns if column in available]
        scanner = dataset.scanner(columns=selected, batch_size=250_000, use_threads=True)
        batch_iterator = (batch.to_pandas() for batch in scanner.to_batches())
    else:
        available = set(_parquet_columns(path))
        selected = [column for column in source_columns if column in available]
        batch_iterator = iter((pd.read_parquet(path, columns=selected),))
    batches_done = 0
    for index, frame in enumerate(batch_iterator, start=1):
        batches_done = index
        total_rows += len(frame)
        content_ids = frame["content_id"].astype("string")
        eligible_mask = content_ids.astype(str).isin(eligible_content_ids)
        version_mask = content_ids.astype(str).isin(version_content_ids)
        masks = {
            "eligible": eligible_mask,
            "historical_version_only": version_mask & ~eligible_mask,
            "unknown": ~version_mask,
        }
        if playback_columns is not None:
            selected_playback = [column for column in playback_selected if column in frame]
            playback_frames.append(frame.loc[eligible_mask, selected_playback].copy())
        refer_path = frame.get(
            "refer_path", pd.Series(pd.NA, index=frame.index, dtype="string")
        ).astype("string")
        channel_mask = refer_path.fillna("").str.contains(
            channel_pattern, case=False, regex=True
        )
        missing_path_mask = refer_path.isna() | refer_path.str.strip().eq("")
        for name, mask in masks.items():
            subset = frame.loc[mask]
            rows[name] += int(mask.sum())
            distinct[name].update(subset["content_id"].dropna().astype(str).unique())
            if "profile_id" in subset:
                profiles[name].update(subset["profile_id"].dropna().astype(str).unique())
            channel_hints[name] += int((mask & channel_mask).sum())
            missing_refer_path[name] += int((mask & missing_path_mask).sum())
        eligible_frame = frame.loc[eligible_mask]
        if "date_time" in eligible_frame:
            missing_date_time_rows += int(
                pd.to_datetime(eligible_frame["date_time"], errors="coerce").isna().sum()
            )
        else:
            missing_date_time_rows += len(eligible_frame)
        durations = pd.to_numeric(
            eligible_frame.get("duration", pd.Series(dtype=float)), errors="coerce"
        ).fillna(0.0)
        duration_over_six_hours += int(durations.gt(6 * 60 * 60).sum())
        duration_over_day += int(durations.gt(24 * 60 * 60).sum())
        if len(durations):
            maximum_duration = max(maximum_duration, float(durations.max()))
        if not in_memory and index % 10 == 0:
            _notify_progress(progress_callback, "interaction_catalog_audit", status="progress", batches_done=index, rows=total_rows)
    by_class = {
        name: {
            "rows": rows[name],
            "row_rate": rows[name] / max(total_rows, 1),
            "distinct_content_ids": len(distinct[name]),
            "profiles": len(profiles[name]),
            "channel_path_hint_rows": channel_hints[name],
            "channel_path_hint_rate": channel_hints[name] / max(rows[name], 1),
            "missing_refer_path_rows": missing_refer_path[name],
            "missing_refer_path_rate": missing_refer_path[name] / max(rows[name], 1),
        }
        for name in class_names
    }
    result = {
        "source_rows": total_rows,
        "classification_policy": (
            "eligible=current active tagged positive-duration catalog; "
            "historical_version_only=known content version but not eligible; "
            "unknown=no supplied content version"
        ),
        "channel_hint_semantics": "refer_path regex only; not a definitive content family",
        "by_catalog_class": by_class,
        "eligible_missing_start_time_rows": missing_date_time_rows,
        "eligible_missing_start_time_rate": missing_date_time_rows
        / max(rows["eligible"], 1),
        "eligible_duration_over_6h_rows": duration_over_six_hours,
        "eligible_duration_over_24h_rows": duration_over_day,
        "eligible_maximum_duration_seconds": maximum_duration,
    }
    if playback_columns is not None:
        playback_source = pd.concat(playback_frames, ignore_index=True) if playback_frames else pd.DataFrame(columns=playback_selected)
        if "create_date" in playback_source:
            playback_source["create_date"] = pd.to_datetime(playback_source["create_date"], errors="coerce")
        configured_cutoff = os.environ.get("RECSYS_VNPT_DATA_END_AT")
        if configured_cutoff and "create_date" in playback_source:
            cutoff = normalize_data_end_at(pd.Timestamp(configured_cutoff))
            assert cutoff is not None
            playback_source = playback_source[pd.to_datetime(playback_source["create_date"], errors="coerce").le(cutoff)].reset_index(drop=True)
    _notify_progress(progress_callback, "interaction_catalog_audit", status="completed", parts=len(files), batches=batches_done, rows=total_rows)
    if playback_columns is not None:
        return result, playback_source.reset_index(drop=True)
    return result


def prepare_canonical_project(
    project_root: str | Path = ".",
    domain: str = "all",
    max_interaction_rows: int | None = None,
    max_behavior_rows: int | None = None,
    include_behavior: bool = True,
    force: bool = False,
    full_source_hash: bool = False,
    target_version: str = DEFAULT_TARGET_VERSION,
    session_gap_minutes: int = DEFAULT_SESSION_GAP_MINUTES,
    user_reference_date: str | pd.Timestamp = "2025-02-20",
    require_precise_create_date: bool = False,
    progress_callback: Callable[..., None] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    if max_interaction_rows is not None and max_interaction_rows < 1:
        raise ValueError("max_interaction_rows must be positive")
    if max_behavior_rows is not None and max_behavior_rows < 1:
        raise ValueError("max_behavior_rows must be positive")
    if target_version != DEFAULT_TARGET_VERSION:
        raise ValueError(f"unsupported target version: {target_version}")
    if session_gap_minutes < 1:
        raise ValueError("session_gap_minutes must be positive")
    root = Path(project_root).resolve()
    source_base = source_root(root)
    source_format = detect_data_format(source_base)
    if source_format == "vnpt" and include_behavior:
        raise ValueError(
            "screen_behavior is not integrated for VNPT batches; set include_behavior=false"
        )
    output = data_artifact_path("canonical", domain, project_root=root)
    output.mkdir(parents=True, exist_ok=True)
    paths = _canonical_output_paths(output)
    skipped: list[dict[str, str]] = []

    if source_format == "legacy":
        content_root = source_artifact_path("mytv_vmp_content", project_root=root)
        source_groups = {
            "user": [resolve_user_metadata_path(root)],
            "interaction": list(source_artifact_path("duration", project_root=root).glob("*.csv"))
            + list(source_artifact_path("duration", project_root=root).glob("*.parquet")),
            "content": [path for path in content_root.rglob("*.json") if "overall_content" not in path.parts],
            "tag": list(source_artifact_path("tags", project_root=root).rglob("TAG.json"))
            + list(source_artifact_path("content_tags", project_root=root).rglob("CONTENT_TO_TAG.json")),
            "rule": [rule_info_path(root)],
        }
    else:
        source_groups = {
            "user": _vnpt_table_files(source_base, "it_customer_info"),
            "interaction": _vnpt_table_files(source_base, "watch_history_v2"),
            "content": [
                path
                for table in (
                    "vmp_content_movie_info_updated",
                    "vmp_content_music_info_updated",
                    "vmp_content_vod_info_updated",
                )
                for path in _vnpt_table_files(source_base, table)
            ],
            "tag": [
                path
                for table in ("tag_definitions", "content_tags")
                for path in _vnpt_table_files(source_base, table)
            ],
            "rule": _vnpt_table_files(source_base, "recommend_rule_full_info"),
        }
    if include_behavior and source_format == "legacy":
        source_groups["behavior"] = list(source_artifact_path("behavior", project_root=root).glob("*.csv"))
    artifacts = [
        artifact
        for role, source_paths in source_groups.items()
        for artifact in build_source_artifacts(source_paths, role, root=root, full_hash=full_source_hash)
    ]
    cache_parameters = {
        "domain": domain,
        "max_interaction_rows": max_interaction_rows,
        "max_behavior_rows": max_behavior_rows,
        "include_behavior": include_behavior,
        "target_version": target_version,
        "session_gap_minutes": session_gap_minutes,
        "require_precise_create_date": require_precise_create_date,
    }
    if source_format == "vnpt":
        cache_parameters["source_format"] = "vnpt"
    fingerprint = cache_fingerprint(
        manifest_fingerprint(artifacts),
        cache_parameters,
        schema_version=13 if source_format == "vnpt" else 12,
    )
    cache_path = output / "cache_metadata.json"
    behavior_cache_ready = (
        not include_behavior or any((output / "behavior").glob("part_*.parquet"))
    )
    partition_cache_ready = output.exists() and _canonical_partition_cache_ready(output)
    if (
        not force
        and cache_is_current(cache_path, fingerprint)
        and all(path.exists() for path in paths.values())
        and behavior_cache_ready
        and partition_cache_ready
    ):
        _notify_progress(progress_callback, "canonical_cache", status="reused", fingerprint=fingerprint)
        data_metrics = json.loads((output / "data_metrics.json").read_text(encoding="utf-8"))
        return paths, data_metrics

    _notify_progress(progress_callback, "canonical_stage", stage="users", status="started")
    users_result = normalize_user_metadata(
        load_user_metadata(project_root=root),
        reference_date=user_reference_date,
    )
    users_path = paths["users"]
    users_result.frame.to_parquet(users_path, index=False)
    users_result.quarantine.to_parquet(output / "users_quarantine.parquet", index=False)
    _notify_progress(progress_callback, "canonical_stage", stage="users", status="completed", rows=len(users_result.frame))

    interactions_path = paths["interactions"]
    date_partition_path = output / "interactions_by_date"
    watch_read_plan = None
    _notify_progress(progress_callback, "canonical_stage", stage="duration_interactions", status="started")
    if max_interaction_rows is None:
        streamed = _stream_duration_dataset(
            root, interactions_path, date_partition_path,
            require_precise_create_date=require_precise_create_date,
            progress_callback=progress_callback,
        )
        raw_username_pair_counts = streamed.raw_username_counts
        username_pair_counts = streamed.username_counts
        member_pair_counts = streamed.member_counts
        interaction_rows = streamed.interaction_rows
        interaction_columns = streamed.interaction_columns
        interaction_part_count = streamed.interaction_parts
        watch_read_plan = streamed.watch_read_plan
    else:
        interactions = pd.concat(
            list(_iter_duration_chunks(
                root,
                max_interaction_rows,
                require_precise_create_date=require_precise_create_date,
                progress_callback=progress_callback,
            )),
            ignore_index=True,
        )
        interactions["profile_id"] = normalize_identifier(
            interactions["profile_id"]
        )
        interactions["content_id"] = normalize_identifier(
            interactions["content_id"]
        )
        raw_username_pair_counts = (
            interactions[["profile_id", "username"]]
            .dropna()
            .groupby(["profile_id", "username"], as_index=False)
            .size()
            .rename(columns={"size": "mapping_interactions"})
        )
        interactions["username"] = normalize_username(interactions["username"])
        username_pair_counts = (
            interactions[["profile_id", "username"]]
            .dropna()
            .groupby(["profile_id", "username"], as_index=False)
            .size()
            .rename(columns={"size": "mapping_interactions"})
        )
        member_pair_counts = (
            interactions[["profile_id", "member_id"]]
            .dropna()
            .groupby(["profile_id", "member_id"], as_index=False)
            .size()
            .rename(columns={"size": "mapping_interactions"})
        )
        for generated in (interactions_path, date_partition_path):
            if generated.exists():
                if generated.is_dir():
                    shutil.rmtree(generated)
                else:
                    generated.unlink()
        interactions.to_parquet(interactions_path, index=False)
        interaction_parts = write_partitioned_interactions(
            interactions, date_partition_path
        )
        interaction_rows = len(interactions)
        interaction_columns = tuple(map(str, interactions.columns))
        interaction_part_count = len(interaction_parts)
    _notify_progress(progress_callback, "canonical_stage", stage="duration_interactions", status="completed", rows=interaction_rows)

    raw_username_pairs = raw_username_pair_counts[
        ["profile_id", "username"]
    ].dropna().copy()
    raw_username_pairs["username"] = normalize_identifier(
        raw_username_pairs["username"]
    )
    raw_username_pairs = raw_username_pairs.drop_duplicates()
    raw_username_counts = raw_username_pairs.groupby("profile_id")["username"].nunique()
    casefold_pairs = raw_username_pairs.copy()
    casefold_pairs["username"] = normalize_username(casefold_pairs["username"])
    casefold_counts = casefold_pairs.drop_duplicates().groupby("profile_id")[
        "username"
    ].nunique()
    case_variant_profiles = set(
        raw_username_counts[raw_username_counts > 1].index
    ) - set(casefold_counts[casefold_counts > 1].index)
    raw_username_pairs[
        raw_username_pairs["profile_id"].isin(case_variant_profiles)
    ].to_parquet(output / "username_case_variants.parquet", index=False)
    profile_mapping, conflicts, mapping_metrics = _mapping_from_pair_counts(
        username_pair_counts, "username"
    )
    conflicts.to_parquet(output / "profile_mapping_conflicts.parquet", index=False)
    member_pair_counts["member_id"] = (
        member_pair_counts["member_id"].astype("string").str.strip()
    )
    member_pair_counts = member_pair_counts[
        member_pair_counts["member_id"].ne("")
        & member_pair_counts["member_id"].ne("0")
    ]
    if member_pair_counts.empty:
        member_conflicts = pd.DataFrame(
            columns=["profile_id", "member_id", "conflict"]
        )
        member_metrics = {
            "unique_pairs": 0,
            "profiles": 0,
            "accounts": 0,
            "profiles_with_multiple_accounts": 0,
            "accounts_with_multiple_profiles": 0,
        }
    else:
        member_mapping, member_conflicts, member_metrics = (
            _mapping_from_pair_counts(member_pair_counts, "member_id")
        )
        member_mapping = member_mapping.rename(
            columns={"mapping_interactions": "member_mapping_interactions"}
        )
        profile_mapping = profile_mapping.merge(
            member_mapping, on="profile_id", how="left"
        )
    member_conflicts.to_parquet(
        output / "member_mapping_conflicts.parquet", index=False
    )
    member_mapping_metrics = {
        "member_unique_pairs": member_metrics["unique_pairs"],
        "profiles_with_member_id": member_metrics["profiles"],
        "member_ids": member_metrics["accounts"],
        "profiles_with_multiple_member_ids": member_metrics[
            "profiles_with_multiple_accounts"
        ],
        "member_ids_with_multiple_profiles": member_metrics[
            "accounts_with_multiple_profiles"
        ],
    }
    registry_text = os.environ.get("RECSYS_VNPT_PROFILE_REGISTRY")
    pending_registry_path: Path | None = None
    registry_profiles_before = 0
    mapping_profiles_observed = int(profile_mapping["profile_id"].nunique()) if "profile_id" in profile_mapping else 0
    if registry_text:
        registry_path = Path(registry_text)
        registry_mode = os.environ.get("RECSYS_VNPT_WATCH_MODE", "full")
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        if registry_path.is_file():
            registry = pd.read_parquet(registry_path)
            registry_profiles_before = int(registry["profile_id"].nunique()) if "profile_id" in registry else 0
            for column in profile_mapping.columns:
                if column not in registry:
                    registry[column] = pd.NA
            for column in registry.columns:
                if column not in profile_mapping:
                    profile_mapping[column] = pd.NA
            registry = registry[profile_mapping.columns].copy()
            observed = profile_mapping.copy()
            prior = registry.set_index("profile_id", drop=False)
            conflicts_count = 0
            for row_index, row in observed.iterrows():
                profile_id = str(row["profile_id"])
                if profile_id in prior.index:
                    old = prior.loc[profile_id]
                    if isinstance(old, pd.DataFrame):
                        old = old.iloc[0]
                    for column in ("username", "member_id"):
                        old_value, new_value = old.get(column), row.get(column)
                        if pd.notna(old_value) and pd.notna(new_value) and str(old_value) != str(new_value):
                            conflicts_count += 1
                    observed.loc[row_index] = old[profile_mapping.columns].to_numpy()
            profile_mapping = pd.concat([registry, observed], ignore_index=True)
            profile_mapping = profile_mapping.drop_duplicates("profile_id", keep="first").reset_index(drop=True)
            _notify_progress(
                progress_callback, "profile_registry_merge", status="completed",
                registry_profiles=len(registry), observed_profiles=len(observed),
                merged_profiles=len(profile_mapping), mapping_conflict_fields=conflicts_count,
                policy="retain_existing_mapping",
            )
        else:
            _notify_progress(
                progress_callback, "profile_registry_bootstrap", status="started",
                profiles=len(profile_mapping), path=str(registry_path),
            )
        pending_registry_path = registry_path
        if registry_mode not in {"recent", "reverse"}:
            _notify_progress(progress_callback, "profile_registry_bootstrap", status="completed", profiles=len(profile_mapping))
    profile_mapping.to_parquet(output / "profile_mapping.parquet", index=False)

    _notify_progress(progress_callback, "canonical_stage", stage="content_snapshots", status="started")
    snapshots, tombstones, content_skipped = _content_sources(root, domain)
    skipped.extend(content_skipped)
    content_result = canonicalize_contents(snapshots, tombstones, require_recommendable=False)
    content_versions = canonicalize_content_versions(snapshots)
    content_versions.to_parquet(paths["content_versions"], index=False)
    _notify_progress(progress_callback, "canonical_stage", stage="content_snapshots", status="completed", versions=len(content_versions))
    if not content_result.quarantine.empty:
        skipped.extend(content_result.quarantine.to_dict("records"))

    _notify_progress(progress_callback, "canonical_stage", stage="tags_and_catalog", status="started")
    tags, content_tags_raw, rules = _load_tags_content_tags_rules(root, source_format)
    content_tags = canonicalize_content_tags(content_tags_raw, tags)
    tag_names = content_tags.groupby("content_id")["tag_name"].agg(lambda values: ", ".join(sorted(set(map(str, values))))).rename("canonical_tag_names")
    contents = content_result.frame.copy()
    contents["content_id"] = contents["content_id"].astype("string")
    contents = contents.merge(tag_names, left_on="content_id", right_index=True, how="left")
    contents["tag_names"] = contents["canonical_tag_names"].fillna(contents.get("tag_names", ""))
    contents = contents.drop(columns=["canonical_tag_names"], errors="ignore")
    if "content_status" in contents:
        contents = contents[contents["content_status"].astype(str).eq("1")]
    contents = contents[contents["tag_names"].fillna("").str.contains(r"\w", regex=True)]
    if "content_duration" in contents:
        contents["content_duration"] = pd.to_numeric(contents["content_duration"], errors="coerce")
        contents = contents[contents["content_duration"].gt(0)]
    contents = contents.drop_duplicates("content_id", keep="last").reset_index(drop=True)
    _notify_progress(progress_callback, "canonical_stage", stage="tags_and_catalog", status="completed", contents=len(contents), tags=len(content_tags))
    contents_path = paths["contents"]
    content_tags_path = paths["content_tags"]
    content_tags.to_parquet(content_tags_path, index=False)

    _notify_progress(progress_callback, "canonical_stage", stage="rule_membership", status="started")
    membership = build_rule_membership_from_ids(content_tags, rules)
    membership = membership[membership["content_id"].astype(str).isin(set(contents["content_id"].astype(str)))]
    membership_path = paths["membership"]
    membership.to_parquet(membership_path, index=False)
    _notify_progress(progress_callback, "canonical_stage", stage="rule_membership", status="completed", pairs=len(membership))

    _notify_progress(progress_callback, "canonical_stage", stage="interaction_audit_and_playback_read", status="started", parts=len(list(interactions_path.glob("*.parquet"))) if interactions_path.is_dir() else 1)
    interaction_catalog_audit, playback_source = _interaction_catalog_audit(
        interactions_path,
        set(contents["content_id"].astype(str)),
        set(content_versions["content_id"].dropna().astype(str)),
        progress_callback=progress_callback,
        playback_columns=["profile_id", "content_id", "create_date", "duration", "uuid", "date_time"],
    )
    _notify_progress(
        progress_callback,
        "canonical_stage",
        stage="interaction_audit_and_playback_read",
        status="completed",
        audit_rows=interaction_catalog_audit["source_rows"],
        playback_rows=len(playback_source),
    )
    _notify_progress(progress_callback, "canonical_stage", stage="playback_events_and_labels", status="started")
    playback_events, sessions, label_metrics = build_playback_events(
        playback_source,
        session_gap_minutes=session_gap_minutes,
    )
    # Keep legacy label fitting by default, with an opt-in cutoff just before Test.
    max_playback_event = pd.to_datetime(
        playback_events["event_end"], errors="coerce"
    ).max()
    if pd.isna(max_playback_event):
        raise ValueError("cannot fit label contract because playback events have no valid event_end")
    from recsys_vnpt.temporal import label_contract_fit_cutoff
    fit_policy = os.environ.get("RECSYS_VNPT_LABEL_FIT_POLICY", "legacy_20d")
    fit_reference_event = max_playback_event
    if fit_policy == "pre_test":
        configured_cutoff = os.environ.get("RECSYS_VNPT_DATA_END_AT")
        if configured_cutoff:
            fit_reference_event = normalize_data_end_at(configured_cutoff)
            assert fit_reference_event is not None
        elif "create_date" in playback_source:
            fit_reference_event = pd.to_datetime(playback_source["create_date"], errors="coerce").max()
            if pd.isna(fit_reference_event):
                raise ValueError("pre_test label policy requires valid interaction create_date values")
    label_fit_cutoff = label_contract_fit_cutoff(
        fit_reference_event,
        policy=fit_policy,
        time_train=int(os.environ.get("RECSYS_VNPT_TIME_TRAIN", "72")),
        time_valid=int(os.environ.get("RECSYS_VNPT_TIME_VALID", "24")),
        time_test=int(os.environ.get("RECSYS_VNPT_TIME_TEST", "24")),
    )
    _notify_progress(
        progress_callback, "label_contract_fit_window", policy=fit_policy,
        fit_cutoff=label_fit_cutoff.isoformat(), max_playback_event=max_playback_event.isoformat(),
        window_reference_event=fit_reference_event.isoformat(),
    )
    label_contract = fit_label_contract(
        contents,
        playback_events,
        domain=domain,
        fit_cutoff=label_fit_cutoff,
        session_gap_minutes=session_gap_minutes,
    )
    contents = apply_atomic_duration(contents, label_contract)
    contents.to_parquet(contents_path, index=False)
    playback_events.to_parquet(paths["playback_events"], index=False)
    playback_partitions = output / "playback_events_by_date"
    if playback_partitions.exists():
        shutil.rmtree(playback_partitions)
    playback_event_partitions = write_partitioned_interactions(
        playback_events, playback_partitions, time_col="event_end"
    )
    sessions.to_parquet(paths["sessions"], index=False)
    _notify_progress(progress_callback, "canonical_stage", stage="playback_events_and_labels", status="completed", events=len(playback_events), sessions=len(sessions))
    label_contract.save(paths["label_contract"])
    label_metrics.update(
        {
            "label_contract_hash": label_contract.artifact_hash,
            "label_contract_fit_cutoff": label_contract.fit_cutoff,
            "atomic_duration_fallback_rows": int(
                contents["atomic_duration_fallback"].sum()
            ),
            "atomic_duration_fallback_rate": float(
                contents["atomic_duration_fallback"].mean()
            )
            if len(contents)
            else 0.0,
        }
    )
    paths["label_metrics"].write_text(
        json.dumps(label_metrics, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    counts = membership[~membership["rule_id"].astype(str).isin(SPECIAL_RULES)].groupby("rule_id")["content_id"].nunique()
    behavior_metrics: dict[str, int] = {}
    if include_behavior:
        _notify_progress(progress_callback, "canonical_stage", stage="behavior", status="started")
        _, behavior_metrics = _write_behavior_parts(root, output / "behavior", max_behavior_rows)
        _notify_progress(progress_callback, "canonical_stage", stage="behavior", status="completed", rows=behavior_metrics.get("behavior_canonical_rows", 0))
        # Shown-not-watched exposure, used only when impression negatives are requested.
        impression_sources = sorted(
            source_artifact_path("behavior", project_root=root).glob("*.csv")
        )
        if impression_sources:
            impressions, impression_metrics = build_impressions(
                impression_sources,
                set(contents["content_id"].astype(str)),
            )
            impressions.to_parquet(output / "impressions.parquet", index=False)
            (output / "impression_metrics.json").write_text(
                json.dumps(impression_metrics, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            behavior_metrics.update(
                {
                    key: value
                    for key, value in impression_metrics.items()
                    if isinstance(value, (int, float))
                }
            )
    if "_source_timestamp" in contents and "_source_timestamp" in tombstones:
        latest_delete = tombstones.groupby(tombstones["content_id"].astype("string"))["_source_timestamp"].max()
        deleted_at = contents["content_id"].map(latest_delete)
        tombstone_leakage = int((deleted_at.notna() & (contents["_source_timestamp"] <= deleted_at)).sum())
    else:
        tombstone_leakage = int(contents["content_id"].astype(str).isin(set(tombstones.get("content_id", pd.Series(dtype=str)).astype(str))).sum())
    role_schemas = {
        "user": schema_hash(users_result.frame.columns),
        "interaction": schema_hash(interaction_columns),
        "content": schema_hash(contents.columns),
        "tag": schema_hash(content_tags.columns),
        "rule": schema_hash(rules.columns),
        "behavior": schema_hash(
            ["profile_id", "username", "content_id", "action", "duration", "create_date"]
        ),
    }
    artifacts = [
        replace(artifact, schema_hash=role_schemas.get(artifact.role))
        for artifact in artifacts
    ]
    source_fingerprint = manifest_fingerprint(artifacts)
    registry_snapshot = None
    registry_text = os.environ.get("RECSYS_VNPT_PROFILE_REGISTRY")
    if registry_text and Path(registry_text).is_file():
        registry_file = Path(registry_text)
        registry_digest = hashlib.sha256()
        with registry_file.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                registry_digest.update(block)
        registry_stat = registry_file.stat()
        registry_snapshot = {
            "sha256": registry_digest.hexdigest(),
            "size_bytes": registry_stat.st_size,
            "profiles": int(profile_mapping["profile_id"].nunique()),
        }
    data_metrics = {
        **content_result.metrics,
        "source_format": source_format,
        **mapping_metrics,
        **member_mapping_metrics,
        "profiles_with_username_case_variants": len(case_variant_profiles),
        "interaction_rows": interaction_rows,
        "watch_read_plan": watch_read_plan,
        "profile_registry_snapshot": registry_snapshot,
        "profile_registry_coverage": {
            "registered_profiles": int(profile_mapping["profile_id"].nunique()),
            "profiles_observed_in_current_window": mapping_profiles_observed,
            "profiles_from_prior_registry": registry_profiles_before,
            "source_scope": "full_source" if os.environ.get("RECSYS_VNPT_WATCH_MODE", "full") == "full" else "prepared_watch_window",
            "complete_for_all_source_profiles": False,
        },
        "interaction_date_partitions": interaction_part_count,
        "content_version_rows": len(content_versions),
        "canonical_user_rows": len(users_result.frame),
        "canonical_content_rows": len(contents),
        "content_rule_rows": len(membership),
        "eligible_normal_rules": int((counts >= 10).sum()),
        "tombstone_leakage": tombstone_leakage,
        "missing_required_columns": int(sum(item.get("reason") == "missing_content_id" for item in skipped)),
        "silent_skipped_files": 0,
        "reported_skipped_files": len(skipped),
        "users_schema_hash": schema_hash(users_result.frame.columns),
        "interactions_schema_hash": schema_hash(interaction_columns),
        "contents_schema_hash": schema_hash(contents.columns),
        "playback_events_schema_hash": schema_hash(playback_events.columns),
        "label_contract_hash": label_contract.artifact_hash,
        "target_version": target_version,
        **label_metrics,
        "source_interaction_rows": interaction_rows,
        "playback_source_rows": len(playback_source),
        "playback_source_rate": len(playback_source) / max(interaction_rows, 1),
        "playback_event_date_partitions": len(playback_event_partitions),
        "interaction_catalog_audit": interaction_catalog_audit,
        "source_fingerprint": source_fingerprint,
        "canonical_fingerprint": fingerprint,
        **behavior_metrics,
    }
    write_source_manifest(output / "source_manifest.json", artifacts, skipped)
    manifest = create_manifest(
        root,
        domain,
        "sprint-0",
        "canonical_data_contract",
        hashes={"source": source_fingerprint, "canonical": fingerprint},
        config={
            "max_interaction_rows": max_interaction_rows,
            "max_behavior_rows": max_behavior_rows,
            "include_behavior": include_behavior,
            "target_version": target_version,
            "session_gap_minutes": session_gap_minutes,
        },
    )
    bundle = MetricBundle(manifest=manifest, data=data_metrics)
    store = MetricsStore(root)
    directory = store.write_bundle(bundle)
    gate = evaluate_gate(bundle, "sprint-0")
    (directory / "gate_result.json").write_text(
        json.dumps(gate.to_dict(), indent=2), encoding="utf-8"
    )
    report = render_markdown(bundle, gate)
    (directory / "report.md").write_text(report, encoding="utf-8")
    data_metrics["metrics_run_id"] = manifest.run_id
    (output / "data_metrics.json").write_text(
        json.dumps(data_metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    if pending_registry_path is not None:
        pending_registry_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_registry = pending_registry_path.with_name(
            f".{pending_registry_path.name}.{os.getpid()}.tmp"
        )
        profile_mapping.to_parquet(temporary_registry, index=False)
        temporary_registry.replace(pending_registry_path)
    if watch_read_plan is not None:
        state_root_text = os.environ.get("RECSYS_VNPT_PREPARE_STATE_ROOT")
        state_root = Path(state_root_text) if state_root_text else output
        state_root.mkdir(parents=True, exist_ok=True)
        state_path = state_root / "incremental_prepare_state.json"
        state_tmp = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
        state_tmp.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "last_successful_prepare_at": pd.Timestamp.now(tz="UTC").isoformat(),
                    "mode": watch_read_plan.get("mode"),
                    "required_history_hours": watch_read_plan.get("required_history_hours"),
                    "effective_data_end_at": watch_read_plan.get("effective_data_end_at"),
                    "event_time_start": watch_read_plan.get("event_time_start"),
                    "event_time_end": watch_read_plan.get("event_time_end"),
                    "files": watch_read_plan.get("source_files", []),
                    "last_prepare_stats": {
                        key: watch_read_plan.get(key)
                        for key in (
                            "raw_files_parsed", "normalized_cache_files_reused",
                            "new_files", "changed_files", "expired_files",
                            "actual_rows", "actual_event_time_start", "actual_event_time_end",
                            "incremental_fallback_reason",
                        )
                    },
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        state_tmp.replace(state_path)
    cache_path.write_text(json.dumps({"fingerprint": fingerprint}, indent=2), encoding="utf-8")
    _notify_progress(progress_callback, "canonical_stage", stage="complete", status="completed", rows=interaction_rows, contents=len(contents))
    return paths, data_metrics
