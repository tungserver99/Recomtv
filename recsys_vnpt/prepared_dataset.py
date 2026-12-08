"""Versioned manifests for canonical and temporal batch preparation."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from recsys_vnpt.batch_contracts import BatchConfig, BatchError, ReadyManifest
from recsys_vnpt.runtime import atomic_write_text
from recsys_vnpt.source_manifest import stable_hash


PREPARED_DATASET_SCHEMA_VERSION = 1
PREPARATION_CONTRACT_VERSION = 2


@dataclass(frozen=True)
class PreparedDatasetPaths:
    artifact_root: Path
    manifest_path: Path
    config_hash: str
    artifact_key: str


@dataclass(frozen=True)
class PreparedDataset:
    artifact_root: Path
    manifest_path: Path
    manifest: dict[str, Any]


def preparation_config(config: BatchConfig, batch_started_at: datetime) -> dict[str, Any]:
    """Only settings that change prepared canonical or temporal artifacts."""
    return {
        "contract_version": PREPARATION_CONTRACT_VERSION,
        "domain": config.domain,
        "include_behavior": config.include_behavior,
        "user_reference_date": batch_started_at.date().isoformat(),
        "window_mode": "relative",
        "time_train": config.time_train,
        "time_valid": config.time_valid,
        "time_test": config.time_test,
        "sequence_mode": "historical",
        "prepare_watch_mode": config.prepare_watch_mode,
        "prepare_watch_lookback_days": config.prepare_watch_lookback_days,
        "prepare_feature_warmup_hours": config.prepare_feature_warmup_hours,
        "prepare_partition_late_days": config.prepare_partition_late_days,
        "profile_registry_mode": config.profile_registry_mode,
        "label_fit_policy": config.label_fit_policy,
        "data_end_at": config.data_end_at,
    }


def prepared_dataset_paths(config: BatchConfig, input_manifest: ReadyManifest) -> PreparedDatasetPaths:
    prepare_config = preparation_config(config, input_manifest.batch_started_at)
    config_hash = stable_hash(prepare_config)
    artifact_key = stable_hash(
        {
            "input_fingerprint": input_manifest.fingerprint,
            "preparation_config_hash": config_hash,
        }
    )
    work_root = config.root("work_root")
    return PreparedDatasetPaths(
        # Keep the on-disk path short for Windows/MAX_PATH; the manifest still
        # records and validates the full 256-bit artifact key.
        artifact_root=work_root / "prepared_artifacts" / artifact_key[:24],
        manifest_path=(
            work_root
            / "prepared_datasets"
            / input_manifest.batch_id
            / f"{artifact_key[:32]}.json"
        ),
        config_hash=config_hash,
        artifact_key=artifact_key,
    )


def _required_artifacts(artifact_root: Path, domain: str) -> list[Path]:
    canonical = artifact_root / "canonical" / domain
    temporal = canonical / "temporal"
    return [
        canonical / "users.parquet",
        canonical / "interactions.parquet",
        canonical / "profile_mapping.parquet",
        canonical / "contents.parquet",
        canonical / "content_versions.parquet",
        canonical / "content_rule_membership.parquet",
        canonical / "playback_events.parquet",
        canonical / "label_contract_v4.json",
        temporal / "windows.json",
        temporal / "train_1.parquet",
        temporal / "train_2.parquet",
        temporal / "train_3.parquet",
        temporal / "validation.parquet",
        temporal / "test.parquet",
    ]


def _artifact_inventory(artifact_root: Path, domain: str) -> list[dict[str, Any]]:
    # Metrics and run reports share the configured data root but can change
    # during retraining/inference. Only canonical and temporal inputs belong
    # to the immutable prepared-dataset inventory.
    canonical_root = artifact_root / "canonical" / domain
    return [
        {
            "path": path.relative_to(artifact_root).as_posix(),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(canonical_root.rglob("*"))
        if path.is_file()
    ]


def _has_playback_date_partitions(artifact_root: Path) -> bool:
    canonical = artifact_root / "canonical"
    return any(
        canonical.glob("*/playback_events_by_date/event_date=*/part-*.parquet")
    )


def write_prepared_dataset_manifest(
    config: BatchConfig,
    input_manifest: ReadyManifest,
    *,
    status: str,
    timings: dict[str, float] | None = None,
    error: str | None = None,
) -> Path:
    """Atomically record progress or completion for this exact input/config pair."""
    if status not in {"PREPARING", "READY", "FAILED"}:
        raise ValueError(f"unsupported prepared dataset status: {status}")
    paths = prepared_dataset_paths(config, input_manifest)
    payload: dict[str, Any] = {
        "schema_version": PREPARED_DATASET_SCHEMA_VERSION,
        "status": status,
        "batch_id": input_manifest.batch_id,
        "batch_started_at": input_manifest.batch_started_at.isoformat(),
        "input_fingerprint": input_manifest.fingerprint,
        "input_fingerprint_mode": input_manifest.fingerprint_mode,
        "preparation_config": preparation_config(config, input_manifest.batch_started_at),
        "data_end_at": config.data_end_at,
        "preparation_config_hash": paths.config_hash,
        "artifact_key": paths.artifact_key,
        "artifact_root": paths.artifact_root.relative_to(config.root("work_root")).as_posix(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "timings_seconds": timings or {},
    }
    if input_manifest.source_format != "legacy":
        payload["source_format"] = input_manifest.source_format
    if error:
        payload["error"] = error
    if status == "READY":
        payload["prepared_at"] = datetime.now(timezone.utc).isoformat()
        missing = [str(path) for path in _required_artifacts(paths.artifact_root, config.domain) if not path.exists()]
        if missing:
            raise BatchError(
                "PREPARED_DATA_UNAVAILABLE",
                f"preparation did not produce required artifacts: {missing[:5]}",
            )
        if not _has_playback_date_partitions(paths.artifact_root):
            raise BatchError(
                "PREPARED_DATA_UNAVAILABLE",
                "preparation did not produce playback event date partitions",
            )
        windows_path = paths.artifact_root / "canonical" / config.domain / "temporal" / "windows.json"
        try:
            windows_payload = json.loads(windows_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise BatchError("PREPARED_DATA_UNAVAILABLE", f"cannot read temporal windows: {error}") from error
        payload["temporal_windows"] = windows_payload.get("windows", [])
        metrics_path = paths.artifact_root / "canonical" / config.domain / "data_metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            payload["preparation_report"] = {
                "effective_data_end_at": config.data_end_at,
                "watch_read_plan": metrics.get("watch_read_plan"),
                "profile_registry_snapshot": metrics.get("profile_registry_snapshot"),
                "interaction_rows": metrics.get("interaction_rows"),
                "canonical_profiles": metrics.get("profiles"),
                "label_contract_hash": metrics.get("label_contract_hash"),
                "label_contract_fit_cutoff": metrics.get("label_contract_fit_cutoff"),
            }
        payload["artifacts"] = _artifact_inventory(paths.artifact_root, config.domain)
        input_root = (config.root("incoming_root") / input_manifest.batch_id).resolve()
        input_files = []
        for row in input_manifest.files:
            source = (input_root / Path(*PurePosixPath(row["path"]).parts)).resolve(strict=True)
            if input_root not in source.parents or not source.is_file():
                raise BatchError("INPUT_INTEGRITY", f"invalid prepared input path: {row['path']}")
            stat = source.stat()
            input_files.append(
                {
                    "path": row["path"],
                    "size_bytes": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
        payload["input_files"] = input_files
    paths.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(paths.manifest_path, json.dumps(payload, indent=2, sort_keys=True, default=str))
    return paths.manifest_path


def _unavailable(config: BatchConfig, batch_id: str, reason: str) -> BatchError:
    return BatchError(
        "PREPARED_DATA_UNAVAILABLE",
        f"{reason} for batch {batch_id}. Run `python -m recsys_vnpt.batch_cli prepare-data "
        f"--config <same-config.json> --batch-id {batch_id}` first.",
    )


def load_prepared_dataset(config: BatchConfig, input_manifest: ReadyManifest) -> PreparedDataset:
    """Resolve only the prepared version pinned to this batch and config."""
    paths = prepared_dataset_paths(config, input_manifest)
    if not paths.manifest_path.is_file():
        # Retrain and inference without an explicit cutoff inherit the one
        # pinned by Prepare. Find candidates matching every other setting.
        batch_dir = paths.manifest_path.parent
        candidates = []
        if batch_dir.is_dir():
            for candidate_path in batch_dir.glob("*.json"):
                try:
                    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
                    recorded_config = candidate.get("preparation_config")
                    recorded_cutoff = candidate.get("data_end_at", (recorded_config or {}).get("data_end_at"))
                    if (
                        candidate.get("status") == "READY"
                        and candidate.get("batch_id") == input_manifest.batch_id
                        and candidate.get("input_fingerprint") == input_manifest.fingerprint
                        and recorded_config == preparation_config(
                            replace(config, data_end_at=recorded_cutoff), input_manifest.batch_started_at
                        )
                    ):
                        candidates.append((candidate_path, recorded_cutoff))
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    continue
        if config.data_end_at is not None:
            matching = [row for row in candidates if row[1] == config.data_end_at]
            if not matching and candidates:
                raise _unavailable(
                    config,
                    input_manifest.batch_id,
                    f"requested data_end_at {config.data_end_at!r} differs from the prepared dataset cutoff; "
                    "run prepare-data again with the requested cutoff",
                )
            candidates = matching
        if len(candidates) == 1:
            _, recorded_cutoff = candidates[0]
            return load_prepared_dataset(replace(config, data_end_at=recorded_cutoff), input_manifest)
        if len(candidates) > 1:
            raise _unavailable(
                config,
                input_manifest.batch_id,
                "multiple prepared cutoffs match this input; specify --data-end-at to select one",
            )
    try:
        payload = json.loads(paths.manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        batch_dir = paths.manifest_path.parent
        if batch_dir.is_dir():
            for other in batch_dir.glob("*.json"):
                try:
                    candidate = json.loads(other.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if candidate.get("input_fingerprint") == input_manifest.fingerprint:
                    raise _unavailable(config, input_manifest.batch_id, "prepared dataset does not match current preparation settings") from error
        raise _unavailable(config, input_manifest.batch_id, "prepared dataset is missing or unreadable") from error

    expected = {
        "schema_version": PREPARED_DATASET_SCHEMA_VERSION,
        "status": "READY",
        "batch_id": input_manifest.batch_id,
        "batch_started_at": input_manifest.batch_started_at.isoformat(),
        "input_fingerprint": input_manifest.fingerprint,
        "preparation_config_hash": paths.config_hash,
        "artifact_key": paths.artifact_key,
    }
    mismatches = [name for name, value in expected.items() if payload.get(name) != value]
    if payload.get("input_fingerprint_mode", "content_sha256") != input_manifest.fingerprint_mode:
        mismatches.append("input_fingerprint_mode")
    if payload.get("source_format", "legacy") != input_manifest.source_format:
        mismatches.append("source_format")
    if mismatches:
        raise _unavailable(config, input_manifest.batch_id, f"prepared dataset manifest mismatch: {mismatches}")

    recorded_inputs = payload.get("input_files")
    if not isinstance(recorded_inputs, list) or len(recorded_inputs) != len(input_manifest.files):
        raise _unavailable(config, input_manifest.batch_id, "prepared dataset input file inventory is missing")
    input_root = (config.root("incoming_root") / input_manifest.batch_id).resolve()
    current_rows = {row["path"]: row for row in input_manifest.files}
    for item in recorded_inputs:
        try:
            relative = PurePosixPath(str(item["path"]))
            if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
                raise ValueError("unsafe input path")
            source = (input_root / Path(*relative.parts)).resolve(strict=True)
            if input_root not in source.parents or not source.is_file():
                raise ValueError("input file is outside the committed batch")
            stat = source.stat()
            committed = current_rows[str(item["path"])]
            if (
                stat.st_size != item["size_bytes"]
                or stat.st_mtime_ns != item["mtime_ns"]
                or stat.st_size != committed["size_bytes"]
            ):
                raise ValueError(f"raw input changed since preparation: {item['path']}")
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise _unavailable(config, input_manifest.batch_id, f"prepared dataset input is invalid: {error}") from error

    work_root = config.root("work_root").resolve()
    try:
        relative = PurePosixPath(str(payload["artifact_root"]))
        if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
            raise ValueError("unsafe artifact root")
        artifact_root = (work_root / Path(*relative.parts)).resolve(strict=True)
        if work_root not in artifact_root.parents or artifact_root != paths.artifact_root.resolve():
            raise ValueError("artifact root does not match the requested dataset")
    except (KeyError, OSError, ValueError) as error:
        raise _unavailable(config, input_manifest.batch_id, f"prepared dataset artifact root is invalid: {error}") from error

    recorded = payload.get("artifacts")
    if not isinstance(recorded, list) or not recorded:
        raise _unavailable(config, input_manifest.batch_id, "prepared dataset artifact inventory is missing")
    for item in recorded:
        try:
            relative = PurePosixPath(str(item["path"]))
            if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
                raise ValueError("unsafe artifact path")
            # Older manifests included every file under artifact_root, including
            # mutable metrics pointers updated by retrain and inference.
            if relative.parts[:2] != ("canonical", config.domain):
                continue
            artifact = (artifact_root / Path(*relative.parts)).resolve(strict=True)
            if artifact_root not in artifact.parents or not artifact.is_file():
                raise ValueError("artifact is not a regular file inside the dataset")
            if artifact.stat().st_size != item["size_bytes"]:
                raise ValueError(f"artifact size changed: {item['path']}")
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise _unavailable(config, input_manifest.batch_id, f"prepared dataset artifact is invalid: {error}") from error

    missing = [str(path) for path in _required_artifacts(artifact_root, config.domain) if not path.exists()]
    if missing:
        raise _unavailable(config, input_manifest.batch_id, f"prepared dataset is missing required artifacts: {missing[:5]}")
    if not _has_playback_date_partitions(artifact_root):
        raise _unavailable(config, input_manifest.batch_id, "prepared dataset is missing playback event date partitions")
    windows_path = artifact_root / "canonical" / config.domain / "temporal" / "windows.json"
    try:
        windows_payload = json.loads(windows_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise _unavailable(config, input_manifest.batch_id, f"temporal windows are unreadable: {error}") from error
    if windows_payload.get("windows", []) != payload.get("temporal_windows"):
        raise _unavailable(config, input_manifest.batch_id, "temporal windows do not match the prepared manifest")
    return PreparedDataset(artifact_root, paths.manifest_path, payload)
