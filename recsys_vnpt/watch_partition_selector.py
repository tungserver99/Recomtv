"""Select VNPT watch-history files before parsing or decompression."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path


_DATE_PARTITION = re.compile(r"data_date=(\d{8})")
_MONTH_PARTITION = re.compile(r"data_month=(\d{6})")


@dataclass(frozen=True)
class WatchReadPlan:
    mode: str
    selected_files: tuple[Path, ...]
    discovered_files: tuple[Path, ...]
    skipped_files: tuple[Path, ...]
    selected_partitions: tuple[str, ...]
    start_at: datetime | None
    end_at: datetime | None
    unknown_partition_files: tuple[Path, ...]


def select_watch_files(
    source_root: str | Path,
    *,
    mode: str = "full",
    cutoff: datetime | None = None,
    lookback_days: int | None = None,
    lookback_hours: int | None = None,
    late_days: int = 1,
    reject_unknown: bool = False,
) -> WatchReadPlan:
    """Choose watch files by path partition; unknown partitions are included safely."""
    if mode not in {"full", "recent"}:
        raise ValueError("prepare_watch_mode must be full or recent")
    if late_days < 0:
        raise ValueError("partition late_days cannot be negative")
    if mode == "recent":
        if (lookback_days is None) == (lookback_hours is None):
            raise ValueError("recent mode requires exactly one of lookback_days or lookback_hours")
        if lookback_days is not None and lookback_days < 1:
            raise ValueError("lookback_days must be positive")
        if lookback_hours is not None and lookback_hours < 1:
            raise ValueError("lookback_hours must be positive")
    files = tuple(sorted(
        path for path in Path(source_root).rglob("*")
        if path.is_file() and path.suffix.lower() in {".deflate", ".parquet"}
    ))
    if mode == "full":
        return WatchReadPlan(mode, files, files, (), (), None, cutoff, ())
    if cutoff is None:
        raise ValueError("recent mode requires an explicit effective data cutoff")
    end_day = cutoff.date()
    exact_start = cutoff - (
        timedelta(hours=lookback_hours)
        if lookback_hours is not None
        else timedelta(days=lookback_days)
    )
    start_day = exact_start.date() - timedelta(days=late_days)
    selected: list[Path] = []
    skipped: list[Path] = []
    unknown: list[Path] = []
    partitions: set[str] = set()
    for path in files:
        match = _DATE_PARTITION.search(str(path))
        if match:
            partition = datetime.strptime(match.group(1), "%Y%m%d").date()
            if start_day <= partition <= end_day:
                selected.append(path)
                partitions.add(match.group(0))
            else:
                skipped.append(path)
            continue
        month = _MONTH_PARTITION.search(str(path))
        if month:
            partition_start = datetime.strptime(month.group(1), "%Y%m").date().replace(day=1)
            next_month = (partition_start.replace(day=28) + timedelta(days=4)).replace(day=1)
            partition_end = next_month - timedelta(days=1)
            if partition_start <= end_day and partition_end >= start_day:
                selected.append(path)
                partitions.add(month.group(0))
            else:
                skipped.append(path)
            continue
        unknown.append(path)
        if not reject_unknown:
            selected.append(path)
    if reject_unknown and unknown:
        examples = [path.as_posix() for path in unknown[:5]]
        raise ValueError(
            f"recent prepare cannot prove the time range for {len(unknown)} unpartitioned files; "
            f"rename/partition them by date or explicitly use legacy full mode. Examples: {examples}"
        )
    # Partition dates are ordered newest first; file ordering stays deterministic.
    selected.sort(key=lambda path: (
        _partition_sort_key(path), str(path)
    ), reverse=True)
    return WatchReadPlan(
        mode, tuple(selected), files, tuple(skipped), tuple(sorted(partitions, reverse=True)),
        exact_start, cutoff, tuple(unknown),
    )


def _partition_sort_key(path: Path) -> str:
    text = str(path)
    date_match = _DATE_PARTITION.search(text)
    if date_match:
        return date_match.group(1)
    month_match = _MONTH_PARTITION.search(text)
    return month_match.group(1) + "00" if month_match else "00000000"
