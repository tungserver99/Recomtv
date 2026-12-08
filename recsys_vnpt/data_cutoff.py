"""Cutoff resolution shared by Prepare and Docker Batch operations."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


_PARTITION = re.compile(r"^data_date=(\d{8})$")


def resolve_data_end_at(
    data_dir: str | Path,
    cli_value: str | None = None,
    config_value: str | None = None,
) -> tuple[str, str]:
    """Resolve cutoff by CLI, config, then latest valid VNPT watch partition."""
    if cli_value is not None:
        from recsys_vnpt.canonical import normalize_data_end_at

        normalize_data_end_at(cli_value)
        return cli_value, "cli"
    if config_value is not None:
        from recsys_vnpt.canonical import normalize_data_end_at

        normalize_data_end_at(config_value)
        return config_value, "config"

    root = Path(data_dir) / "watch_history_v2"
    dates = []
    try:
        partitions = root.iterdir()
        for partition in partitions:
            match = _PARTITION.fullmatch(partition.name)
            if not match or not partition.is_dir():
                continue
            try:
                dates.append(datetime.strptime(match.group(1), "%Y%m%d").date())
            except ValueError:
                continue
    except OSError:
        dates = []
    if not dates:
        raise ValueError(
            f"cannot automatically determine data_end_at: no valid data_date=YYYYMMDD partition "
            f"found under {root}"
        )
    latest = max(dates).isoformat()
    return f"{latest}T23:59:59+07:00", "latest_watch_partition"
