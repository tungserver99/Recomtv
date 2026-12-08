import json
import os
import pickle
import sys
from datetime import datetime, timezone

import pytest

from recsys_vnpt.batch_contracts import (
    BatchConfig,
    BatchError,
    load_and_validate_ready,
    load_config,
    wait_for_ready,
    write_ready_manifest,
)
from recsys_vnpt.batch_state import BatchLock, BatchStatus

BATCH_STARTED = datetime(2025, 3, 1, 8, 30, tzinfo=timezone.utc)


def _batch(tmp_path, name="b1", batch_started_at=BATCH_STARTED):
    batch = tmp_path / name
    for relative in (
        "duration/part.csv",
        "mytv_vmp_content/20250101/content_movie.json",
        "tags/20250101/TAG.json",
        "content_tags/20250101/CONTENT_TO_TAG.json",
        "month_mytv_info.parquet",
    ):
        path = batch / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    write_ready_manifest(batch, batch_started_at=batch_started_at)
    return batch


def _rewrite_ready(batch, mutate):
    ready = json.loads((batch / "_READY.json").read_text())
    mutate(ready)
    (batch / "_READY.json").write_text(json.dumps(ready))


def test_ready_manifest_defaults_to_a_metadata_fingerprint(tmp_path):
    first_batch = _batch(tmp_path / "x", "b1")
    second_batch = _batch(tmp_path / "y", "b2")
    fixed_ns = 1_740_000_000_000_000_000
    for batch in (first_batch, second_batch):
        for path in batch.rglob("*"):
            if path.is_file() and path.name != "_READY.json":
                os.utime(path, ns=(fixed_ns, fixed_ns))
        write_ready_manifest(batch, batch_started_at=BATCH_STARTED, verify_input_hashes=False)
    first = load_and_validate_ready(first_batch, "b1")
    second = load_and_validate_ready(second_batch, "b2")
    assert first.batch_started_at == BATCH_STARTED
    assert len(first.files) == 5
    # Same files under another batch id produce the same metadata identity.
    assert first.fingerprint == second.fingerprint


def test_ready_manifest_persists_the_resolved_cutoff_and_source(tmp_path):
    batch = _batch(tmp_path, "b1")
    write_ready_manifest(
        batch,
        data_end_at="2025-02-20T23:59:59+07:00",
        data_end_at_source="latest_watch_partition",
    )

    ready = load_and_validate_ready(batch, "b1")

    assert ready.data_end_at == "2025-02-20T23:59:59+07:00"
    assert ready.data_end_at_source == "latest_watch_partition"


def test_ready_manifest_can_update_logical_batch_id_only_when_explicitly_allowed(tmp_path):
    batch = _batch(tmp_path, "data")
    raw = json.loads((batch / "_READY.json").read_text())
    raw["batch_id"] = "data_new_test"
    (batch / "_READY.json").write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(BatchError, match="batch id does not match"):
        write_ready_manifest(batch, batch_id="data")

    write_ready_manifest(batch, batch_id="data", allow_batch_id_update=True)

    assert load_and_validate_ready(batch, "data").batch_id == "data"


def test_ready_manifest_detects_vnpt_format_and_separates_its_fingerprint(tmp_path):
    legacy = load_and_validate_ready(_batch(tmp_path / "legacy", "legacy"), "legacy")
    batch = tmp_path / "vnpt" / "vnpt"
    for table in (
        "watch_history_v2", "it_customer_info", "vmp_content_movie_info_updated",
        "vmp_content_music_info_updated", "vmp_content_vod_info_updated",
        "tag_definitions", "content_tags", "recommend_rule_full_info",
    ):
        path = batch / table / "data_month=202611" / "part.deflate"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"source")
    write_ready_manifest(batch, batch_started_at=BATCH_STARTED)

    vnpt = load_and_validate_ready(batch, "vnpt")

    assert vnpt.source_format == "vnpt"
    assert json.loads((batch / "_READY.json").read_text())["source_format"] == "vnpt"
    assert vnpt.fingerprint != legacy.fingerprint


def test_source_format_detection_rejects_partial_mixed_and_unknown_layouts():
    from recsys_vnpt.data_sources import detect_data_format_from_names

    with pytest.raises(ValueError, match="Incomplete VNPT"):
        detect_data_format_from_names(["watch_history_v2", "it_customer_info"])
    with pytest.raises(ValueError, match="mixes legacy and VNPT"):
        detect_data_format_from_names(["watch_history_v2", "duration"])
    with pytest.raises(ValueError, match="Cannot identify"):
        detect_data_format_from_names(["unrecognized_table"])


def test_metadata_ready_manifest_skips_content_hashes_and_checks_mtime(tmp_path, monkeypatch):
    import recsys_vnpt.batch_contracts as contracts

    batch = tmp_path / "b1"
    for relative in (
        "duration/part.csv",
        "mytv_vmp_content/20250101/content_movie.json",
        "tags/20250101/TAG.json",
        "content_tags/20250101/CONTENT_TO_TAG.json",
        "month_mytv_info.parquet",
    ):
        path = batch / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")

    def fail_hash(_path):
        raise AssertionError("metadata mode must not read file contents")

    monkeypatch.setattr(contracts, "sha256_file", fail_hash)
    write_ready_manifest(batch, batch_started_at=BATCH_STARTED, verify_input_hashes=False)
    raw = json.loads((batch / "_READY.json").read_text())
    assert raw["fingerprint_mode"] == "metadata_path_size_mtime_v1"
    assert all("sha256" not in row and "modified_ns" in row for row in raw["files"])

    manifest = load_and_validate_ready(batch, "b1", verify_checksums=False)
    assert manifest.fingerprint_mode == "metadata_path_size_mtime_v1"
    assert manifest.fingerprint

    path = batch / "duration/part.csv"
    stat = path.stat()
    import os

    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    with pytest.raises(BatchError, match="mtime mismatch"):
        load_and_validate_ready(batch, "b1", verify_checksums=False)


def test_metadata_manifest_cannot_claim_content_checksum_verification(tmp_path):
    batch = tmp_path / "b1"
    for relative in (
        "duration/part.csv",
        "mytv_vmp_content/20250101/content_movie.json",
        "tags/20250101/TAG.json",
        "content_tags/20250101/CONTENT_TO_TAG.json",
        "month_mytv_info.parquet",
    ):
        path = batch / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    write_ready_manifest(batch, batch_started_at=BATCH_STARTED, verify_input_hashes=False)
    with pytest.raises(BatchError, match="metadata fingerprint"):
        load_and_validate_ready(batch, "b1", verify_checksums=True)


def test_batch_config_metadata_validation_is_the_default(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(roots))
    assert load_config(config_path).verify_input_hashes is False
    config_path.write_text(json.dumps({**roots, "verify_input_hashes": False}))
    assert load_config(config_path).verify_input_hashes is False


def test_batch_config_defaults_keep_legacy_training_windows(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    legacy = BatchConfig(**roots)
    assert legacy.profile_selection == "active_mapped"
    assert legacy.prepare_watch_mode == "full"
    assert legacy.label_fit_policy == "legacy_20d"
    assert legacy.feature_window_hours == (24, 120)


def test_feature_windows_follow_temporal_config_and_allow_explicit_hours(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    config = BatchConfig(**roots, time_train=72, time_valid=72, time_test=24)
    assert config.feature_window_hours == (72, 312)

    configured = BatchConfig(
        **roots,
        time_train=72,
        time_valid=72,
        time_test=24,
        feature_recent_hours=36,
        feature_long_hours=240,
    )
    assert configured.feature_window_hours == (36, 240)


def test_feature_long_window_must_exceed_recent(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    with pytest.raises(BatchError, match="feature_long_hours must exceed"):
        BatchConfig(**roots, feature_recent_hours=48, feature_long_hours=48)
    recent = BatchConfig(**roots, time_train=240, time_valid=24, time_test=24,
                         prepare_watch_mode="recent", prepare_watch_lookback_days=32)
    assert recent.time_valid == 24


def test_default_batch_id_does_not_change_model_or_prepared_cache_identity(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    first = BatchConfig(**roots, default_batch_id="data")
    second = BatchConfig(**roots, default_batch_id="customer-batch")

    assert first.page_fingerprint() == second.page_fingerprint()


def test_one_model_device_defaults_to_cuda_and_overrides_legacy_gbdt_device(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    default = BatchConfig(**roots)
    legacy = BatchConfig(**roots, gbdt_device="cpu")
    shared = BatchConfig(**roots, device="cuda", gbdt_device="cpu")

    assert default.execution_device == "cuda"
    assert legacy.execution_device == "cpu"
    assert shared.execution_device == "cuda"


@pytest.mark.parametrize(
    "tamper, message",
    [
        (lambda b: (b / "duration/part.csv").write_text("duration/part.csX"), "mtime mismatch"),
        (lambda b: (b / "duration/part.csv").write_text("x"), "size"),
        (lambda b: (b / "duration/extra.csv").write_text("x"), "not in the manifest"),
        (lambda b: _rewrite_ready(b, lambda r: r["files"][0].update(path="../escape")), "unsafe"),
        (lambda b: _rewrite_ready(b, lambda r: r["files"][0].update(path="/abs")), "unsafe"),
        (lambda b: _rewrite_ready(b, lambda r: r["files"].append(dict(r["files"][0]))), "duplicate"),
        (lambda b: _rewrite_ready(b, lambda r: r.update(batch_started_at="2025-03-01T00:00:00")), "timezone"),
        (lambda b: _rewrite_ready(b, lambda r: r.update(batch_id="other")), "batch id"),
        (
            lambda b: _rewrite_ready(
                b, lambda r: r.update(files=[f for f in r["files"] if not f["path"].startswith("tags/")])
            )
            or (b / "tags/20250101/TAG.json").unlink(),
            "required sources",
        ),
    ],
)
def test_ready_manifest_rejects_anything_it_cannot_vouch_for(tmp_path, tamper, message):
    batch = _batch(tmp_path)
    tamper(batch)
    with pytest.raises(BatchError, match=message) as error:
        load_and_validate_ready(batch, "b1")
    assert error.value.exit_code == 11


@pytest.mark.skipif(sys.platform == "win32", reason="requires symlink creation")
def test_ready_manifest_rejects_a_symlink_out_of_the_batch(tmp_path):
    batch = _batch(tmp_path)
    outside = tmp_path / "outside.csv"
    outside.write_text("secret")
    (batch / "duration" / "link.csv").symlink_to(outside)
    with pytest.raises(BatchError, match="not in the manifest"):
        write_ready_manifest(batch, batch_started_at=BATCH_STARTED)


def test_ready_manifest_uses_one_stable_start_and_separate_manifest_completion_time(tmp_path):
    batch = _batch(tmp_path)
    first = load_and_validate_ready(batch, "b1")
    ready_before = (batch / "_READY.json").read_bytes()

    write_ready_manifest(batch)

    second = load_and_validate_ready(batch, "b1")
    assert second.batch_started_at == BATCH_STARTED
    assert second.created_at == first.created_at
    assert (batch / "_READY.json").read_bytes() == ready_before
    with pytest.raises(BatchError, match="conflicts"):
        write_ready_manifest(batch, batch_started_at=datetime(2025, 3, 4, 8, 30, tzinfo=timezone.utc))


def test_make_ready_refreshes_metadata_when_input_changes(tmp_path):
    batch = _batch(tmp_path)
    first = load_and_validate_ready(batch, "b1", verify_checksums=False)
    source = batch / "duration/part.csv"
    source.write_text("a changed but valid input", encoding="utf-8")

    write_ready_manifest(batch)
    refreshed = load_and_validate_ready(batch, "b1", verify_checksums=False)

    assert refreshed.fingerprint != first.fingerprint
    assert refreshed.batch_started_at == first.batch_started_at


def test_ready_manifest_generates_timezone_aware_start_when_not_supplied(tmp_path):
    batch = _batch(tmp_path, "auto", batch_started_at=None)
    manifest = load_and_validate_ready(batch, "auto")
    assert manifest.batch_started_at.tzinfo is not None
    assert manifest.batch_started_at.utcoffset() is not None


def test_legacy_ready_manifest_maps_data_cutoff_to_batch_start_without_rewriting(tmp_path):
    batch = _batch(tmp_path)
    raw = json.loads((batch / "_READY.json").read_text())
    raw["schema_version"] = 1
    raw["data_cutoff"] = raw.pop("batch_started_at")
    (batch / "_READY.json").write_text(json.dumps(raw))

    manifest = load_and_validate_ready(batch, "b1")

    assert manifest.batch_started_at == BATCH_STARTED
    assert json.loads((batch / "_READY.json").read_text())["schema_version"] == 1


def test_batch_timestamp_reader_prefers_new_field_and_falls_back_to_legacy_data_cutoff():
    from recsys_vnpt.batch_contracts import batch_started_at_from_metadata

    legacy = {"data_cutoff": "2025-03-01T08:30:00+00:00"}
    current = {
        "batch_started_at": "2025-03-02T08:30:00+00:00",
        "data_cutoff": "2025-03-01T08:30:00+00:00",
    }

    assert batch_started_at_from_metadata(legacy) == BATCH_STARTED
    assert batch_started_at_from_metadata(current) == datetime(2025, 3, 2, 8, 30, tzinfo=timezone.utc)


def test_waiting_for_input_times_out_without_sleeping_for_real(tmp_path):
    clock = iter(range(0, 1000, 10))
    with pytest.raises(BatchError, match="INPUT_TIMEOUT") as error:
        wait_for_ready(tmp_path, timeout_seconds=30, poll_seconds=10, clock=lambda: next(clock), sleep=lambda _: None)
    assert error.value.exit_code == 10


def test_config_rejects_unknown_keys_and_impossible_pages(tmp_path):
    roots = {name: str(tmp_path) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**roots, "num_shard": 4}))
    with pytest.raises(BatchError, match="unknown config keys"):
        load_config(path)
    with pytest.raises(BatchError, match="contents_per_rule_max"):
        BatchConfig(**roots, contents_per_rule_max=40)
    with pytest.raises(BatchError, match="CONFIG_INVALID"):
        load_config(path.with_name("missing.json"))


def test_standard_gxep_configs_use_project_relative_roots_and_preset():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    test = load_config(root / "configs" / "gxep-test.json")
    production = load_config(root / "configs" / "gxep-production.json")

    assert test.ordering.content_ordering == "ensemble"
    assert test.ordering.rule_ordering == "learned_rrf"
    assert test.root("work_root") == root / "data" / "gxep_batch_test" / "work"
    assert production.root("delivery_root") == root / "data" / "gxep_batch" / "delivery"
    assert production.fcn_epochs == BatchConfig(
        incoming_root="data", work_root="data", delivery_root="data", model_registry="data"
    ).fcn_epochs


def test_batch_errors_survive_a_process_boundary():
    error = pickle.loads(pickle.dumps(BatchError("OUTPUT_INVALID", "shard 3")))
    assert (error.code, error.message, error.exit_code) == ("OUTPUT_INVALID", "shard 3", 40)


def test_status_moves_forward_only_and_records_the_failure(tmp_path):
    status = BatchStatus(tmp_path / "status.json", "b1", "inference")
    status.begin()
    status.transition("VALIDATING_INPUT")
    with pytest.raises(RuntimeError, match="illegal transition"):
        status.transition("WAITING_INPUT")
    status.fail(BatchError("INPUT_INTEGRITY", "bad hash"))
    document = status.read()
    assert document["phase"] == "FAILED"
    assert document["details"]["error_stage"] == "VALIDATING_INPUT"
    assert (tmp_path / "log.jsonl").read_text().count("\n") == 3


def test_a_held_lock_refuses_a_second_owner(tmp_path):
    with BatchLock(tmp_path, "inference-b1"):
        with pytest.raises(BatchError, match="BATCH_LOCKED"):
            with BatchLock(tmp_path, "inference-b1"):
                pass
    with BatchLock(tmp_path, "inference-b1"):
        pass
