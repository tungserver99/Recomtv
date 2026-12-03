"""Persisted learned scorers and the pointer to the promoted one.

Inference never fits a scorer: retraining writes an immutable bundle, a gate
decides whether it is promoted, and inference loads whatever the pointer names.
A bundle is unpickled only after its SHA-256 and library versions check out,
and only from the deployment's own model store.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from recsys_vnpt.content_scorer import (
    FEATURE_COLUMNS as CONTENT_FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION as CONTENT_FEATURE_SCHEMA_VERSION,
    ContentScorerModel,
)
from recsys_vnpt.orderings import FcnModel, load_fcn_models
from recsys_vnpt.rule_scorer import (
    FEATURE_COLUMNS as RULE_FEATURE_COLUMNS,
    FEATURE_SCHEMA_VERSION as RULE_FEATURE_SCHEMA_VERSION,
    RuleScorerModel,
)
from recsys_vnpt.runtime import atomic_write_text
from recsys_vnpt.source_manifest import sha256_file, stable_hash


BUNDLE_SCHEMA_VERSION = 1
MODEL_FILE = "scorers.joblib"
MANIFEST_FILE = "bundle.json"
PROMOTED = "promoted_model.json"
PREVIOUS = "previous_model.json"
FCN_DIR = "fcn"
FCN_FILES = ("best_model_v2.pth", "feature_contract_v2.json")


class BundleError(RuntimeError):
    """A bundle is missing, corrupt, or incompatible with this environment."""


def _xgboost_version() -> str | None:
    try:
        import xgboost
    except ImportError:
        return None
    return xgboost.__version__


def _library_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    if _xgboost_version() is not None:
        versions["xgboost"] = _xgboost_version()
    return versions


def save_bundle(
    models_root: str | Path,
    rule_model: RuleScorerModel,
    content_model: ContentScorerModel,
    metadata: dict[str, Any],
    fcn_dirs: dict[str, str | Path] | None = None,
) -> Path:
    """Write a new immutable bundle under ``models_root`` and return its path.

    ``fcn_dirs`` maps an FCN family to the directory its training wrote; the
    checkpoint and contract are copied in and recorded by file metadata."""
    root = Path(models_root)
    feature_hours = (
        rule_model.feature_recent_hours,
        rule_model.feature_long_hours,
    )
    if feature_hours != (
        content_model.feature_recent_hours,
        content_model.feature_long_hours,
    ):
        raise BundleError("Rule and Content scorer feature horizons do not match")
    recent_hours, long_hours = feature_hours
    if (
        isinstance(recent_hours, bool)
        or not isinstance(recent_hours, int)
        or isinstance(long_hours, bool)
        or not isinstance(long_hours, int)
        or recent_hours <= 0
        or long_hours <= recent_hours
    ):
        raise BundleError("scorer bundle requires valid recent/long feature horizons; retrain the scorers")
    root.mkdir(parents=True, exist_ok=True)
    created = datetime.now(timezone.utc)
    stage = root / f".{uuid.uuid4().hex}.stage"
    stage.mkdir()
    try:
        joblib.dump({"rule": rule_model, "content": content_model}, stage / MODEL_FILE)
        model_path = stage / MODEL_FILE
        model_stat = model_path.stat()
        model_metadata = {"size_bytes": model_stat.st_size, "modified_ns": model_stat.st_mtime_ns}
        fcn: dict[str, dict[str, Any]] = {}
        for family, source in sorted((fcn_dirs or {}).items()):
            target = stage / FCN_DIR / family
            target.mkdir(parents=True)
            for name in FCN_FILES:
                shutil.copy2(Path(source) / name, target / name)
            fcn[family] = {}
            for name in FCN_FILES:
                stat = (target / name).stat()
                fcn[family][name] = {"size_bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}
        identity = stable_hash([model_metadata, fcn])
        bundle_id = f"{created:%Y%m%dT%H%M%SZ}_{identity[:12]}"
        libraries = _library_versions()
        if fcn:
            import torch

            libraries["torch"] = torch.__version__
        manifest = {
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "bundle_id": bundle_id,
            "created_at": created.isoformat(),
            "model_file": MODEL_FILE,
            "model_file_metadata": model_metadata,
            "bundle_identity": identity,
            "fcn": fcn,
            "libraries": libraries,
            "rule_scorer": rule_model.metrics,
            "content_scorer": content_model.metrics,
            "historical_feature_contract": {
                "schema_version": max(
                    RULE_FEATURE_SCHEMA_VERSION, CONTENT_FEATURE_SCHEMA_VERSION
                ),
                "feature_recent_hours": recent_hours,
                "feature_long_hours": long_hours,
                "rule_feature_columns": list(RULE_FEATURE_COLUMNS),
                "content_feature_columns": list(CONTENT_FEATURE_COLUMNS),
            },
            **metadata,
        }
        (stage / MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        target = root / bundle_id
        os.replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return target


def read_bundle_manifest(bundle: str | Path) -> dict[str, Any]:
    path = Path(bundle) / MANIFEST_FILE
    if not path.is_file():
        raise BundleError(f"bundle manifest is missing: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise BundleError(f"unsupported bundle schema: {manifest.get('schema_version')}")
    return manifest


def require_dynamic_feature_contract(manifest: dict[str, Any]) -> dict[str, Any]:
    """Require the current production history feature schema and horizons."""
    contract = manifest.get("historical_feature_contract")
    if not isinstance(contract, dict):
        raise BundleError(
            "model bundle uses the legacy fixed 30/90-day feature schema; "
            "run run-retrain with the current production config before inference"
        )
    if contract.get("schema_version") != max(
        RULE_FEATURE_SCHEMA_VERSION, CONTENT_FEATURE_SCHEMA_VERSION
    ):
        raise BundleError(
            "model bundle has an unsupported historical feature schema; "
            "run run-retrain with the current production config"
        )
    if contract.get("rule_feature_columns") != list(RULE_FEATURE_COLUMNS) or contract.get(
        "content_feature_columns"
    ) != list(CONTENT_FEATURE_COLUMNS):
        raise BundleError(
            "model bundle feature columns do not match this code; retrain the production scorers"
        )
    recent = contract.get("feature_recent_hours")
    long = contract.get("feature_long_hours")
    if (
        isinstance(recent, bool)
        or not isinstance(recent, int)
        or isinstance(long, bool)
        or not isinstance(long, int)
        or recent <= 0
        or long <= recent
    ):
        raise BundleError("model bundle has invalid historical feature horizons; retrain the production scorers")
    return contract


def load_bundle(
    bundle: str | Path,
) -> tuple[RuleScorerModel, ContentScorerModel, dict[str, Any]]:
    """Verify, then load. A pickle from another scikit-learn release is refused
    rather than trusted: tree internals are not stable across versions."""
    manifest = read_bundle_manifest(bundle)
    model_path = Path(bundle) / manifest["model_file"]
    if not model_path.is_file():
        raise BundleError(f"bundle payload is missing: {model_path}")
    expected_metadata = manifest.get("model_file_metadata")
    if expected_metadata is not None:
        stat = model_path.stat()
        if stat.st_size != expected_metadata.get("size_bytes") or stat.st_mtime_ns != expected_metadata.get("modified_ns"):
            raise BundleError(f"bundle payload metadata changed: {model_path}")
    elif "model_sha256" in manifest and sha256_file(model_path) != manifest["model_sha256"]:
        # Compatibility for bundles created before metadata-only manifests.
        raise BundleError(f"bundle payload is corrupt: {model_path}")
    trained_with = manifest["libraries"].get("scikit-learn")
    if trained_with != sklearn.__version__:
        raise BundleError(
            f"bundle was trained with scikit-learn {trained_with}, this environment "
            f"has {sklearn.__version__}; retrain under the serving environment"
        )
    uses_xgboost = "xgboost" in (
        manifest.get("rule_scorer", {}).get("rule_scorer_backend"),
        manifest.get("content_scorer", {}).get("content_scorer_backend"),
    )
    if uses_xgboost and manifest["libraries"].get("xgboost") != _xgboost_version():
        raise BundleError(
            f"bundle was trained with xgboost {manifest['libraries'].get('xgboost')}, this environment "
            f"has {_xgboost_version()}; retrain under the serving environment"
        )
    payload = joblib.load(model_path)
    contract = manifest.get("historical_feature_contract")
    if contract is not None:
        require_dynamic_feature_contract(manifest)
        for name in ("rule", "content"):
            model = payload[name]
            if (
                getattr(model, "feature_recent_hours", None)
                != contract["feature_recent_hours"]
                or getattr(model, "feature_long_hours", None)
                != contract["feature_long_hours"]
            ):
                raise BundleError(f"{name} scorer payload does not match its feature contract")
    return payload["rule"], payload["content"], manifest


def bundle_identity(manifest: dict[str, Any]) -> str:
    """Stable identity of a bundle, with compatibility for older SHA manifests."""
    return manifest.get("bundle_identity", manifest.get("bundle_sha256", manifest.get("model_sha256", "")))


def load_bundle_fcn(
    bundle: str | Path, families: tuple[str, ...], device: str = "auto"
) -> dict[str, FcnModel]:
    """Load the bundle's FCN models after checking stored file metadata."""
    manifest = read_bundle_manifest(bundle)
    stored = manifest.get("fcn", {})
    missing = [family for family in families if family not in stored]
    if missing:
        raise BundleError(
            f"bundle {manifest['bundle_id']} has no FCN model for {missing}; "
            "run run-retrain with this ordering first"
        )
    for family in families:
        for name, expected in stored[family].items():
            path = Path(bundle) / FCN_DIR / family / name
            if not path.is_file():
                raise BundleError(f"bundle FCN file is missing: {path}")
            stat = path.stat()
            if isinstance(expected, dict):
                if stat.st_size != expected.get("size_bytes") or stat.st_mtime_ns != expected.get("modified_ns"):
                    raise BundleError(f"bundle FCN file metadata changed: {path}")
            elif sha256_file(path) != expected:
                # Compatibility for FCN entries from older bundles.
                raise BundleError(f"bundle FCN file is corrupt: {path}")
    return load_fcn_models(Path(bundle) / FCN_DIR, families, device=device)


def promoted_bundle(registry: str | Path) -> Path | None:
    """Resolve the promoted bundle from a portable pointer.

    New pointers store a path relative to the registry's parent. Older
    pointers may contain an absolute path from another OS;
    when that path is not usable here, resolve the immutable bundle by ID.
    """
    registry = Path(registry)
    pointer = registry / PROMOTED
    if not pointer.is_file():
        return None
    document = json.loads(pointer.read_text(encoding="utf-8"))
    raw_path = document.get("bundle_path")
    candidate = None
    if raw_path:
        raw = Path(raw_path)
        candidate = raw if raw.is_absolute() else registry.parent / raw
        if candidate.is_dir():
            return candidate.resolve()

    bundle_id = document.get("bundle_id")
    if bundle_id:
        for by_id in (
            registry.parent / "work" / "models" / str(bundle_id),
            registry.parent / "models" / str(bundle_id),
        ):
            if by_id.is_dir():
                return by_id.resolve()
        if candidate is None:
            candidate = registry.parent / "work" / "models" / str(bundle_id)
    if candidate is None:
        raise BundleError(f"promoted model pointer is missing bundle_path and bundle_id: {pointer}")
    return candidate


def promote(registry: str | Path, bundle: str | Path, gate: dict[str, Any]) -> None:
    """Point production at ``bundle``; the previous pointer is kept for rollback."""
    registry = Path(registry)
    manifest = read_bundle_manifest(bundle)
    current = registry / PROMOTED
    if current.is_file():
        atomic_write_text(registry / PREVIOUS, current.read_text(encoding="utf-8"))
    atomic_write_text(
        current,
        json.dumps(
            {
                "bundle_id": manifest["bundle_id"],
                # Keep the pointer valid when the same checkout is opened via
                # Windows, WSL, or another machine at a different root path.
                "bundle_path": Path(
                    os.path.relpath(Path(bundle).resolve(), registry.parent.resolve())
                ).as_posix(),
                "model_identity": bundle_identity(manifest),
                "promoted_at": datetime.now(timezone.utc).isoformat(),
                "gate": gate,
            },
            indent=2,
            sort_keys=True,
            default=str,
        ),
    )
