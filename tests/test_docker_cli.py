from pathlib import Path, PurePosixPath
import json

import pytest

from recsys_vnpt.data_cutoff import resolve_data_end_at
from recsys_vnpt.batch_contracts import BatchConfig
import recsys_vnpt.docker_cli as docker_cli
from recsys_vnpt.docker_cli import _path_in_mount, _runtime_config


def test_latest_watch_partition_resolves_to_local_end_of_day(tmp_path):
    watch = tmp_path / "watch_history_v2"
    for name in ("data_date=20250218", "data_date=20250220", "data_date=invalid"):
        (watch / name).mkdir(parents=True)
    (watch / "data_date=20250221.txt").write_text("not a partition")

    assert resolve_data_end_at(tmp_path) == (
        "2025-02-20T23:59:59+07:00", "latest_watch_partition"
    )


def test_data_end_at_priority_cli_then_config_then_partition(tmp_path):
    (tmp_path / "watch_history_v2" / "data_date=20250220").mkdir(parents=True)

    assert resolve_data_end_at(
        tmp_path, "2025-02-15T23:59:59+07:00", "2025-02-18T23:59:59+07:00"
    ) == ("2025-02-15T23:59:59+07:00", "cli")
    assert resolve_data_end_at(tmp_path, None, "2025-02-18T23:59:59+07:00") == (
        "2025-02-18T23:59:59+07:00", "config"
    )


def test_partition_cutoff_errors_when_no_valid_partition_exists(tmp_path):
    (tmp_path / "watch_history_v2" / "data_date=20250230").mkdir(parents=True)

    with pytest.raises(ValueError, match="no valid data_date=YYYYMMDD partition"):
        resolve_data_end_at(tmp_path)


def test_docker_paths_relative_to_project_resolve_inside_mount():
    assert _path_in_mount(
        "./data/snapshot", PurePosixPath("/app/data"), "MYTV_HOST_DATA_ROOT", allow_missing=True
    ) == "/app/data/snapshot"


def test_absolute_host_path_maps_only_from_its_mount(monkeypatch, tmp_path):
    target = tmp_path / "snapshot"
    target.mkdir()
    monkeypatch.setenv("MYTV_HOST_DATA_ROOT", str(tmp_path))

    assert _path_in_mount(str(target), PurePosixPath("/app/data"), "MYTV_HOST_DATA_ROOT") == (
        "/app/data/snapshot"
    )
    with pytest.raises(ValueError, match="inside"):
        _path_in_mount(str(tmp_path.parent / "outside"), PurePosixPath("/app/data"), "MYTV_HOST_DATA_ROOT")


def test_docker_cli_keeps_configured_runtime_roots_when_runtime_dir_is_omitted():
    source = BatchConfig(
        incoming_root="data", work_root="data/work", delivery_root="data/delivery",
        model_registry="data/registry",
    )

    effective = _runtime_config(source, "/tmp/batch-links")

    assert source.incoming_root == "data"
    assert effective.incoming_root == "/tmp/batch-links"
    assert effective.work_root == "/app/data/work"
    assert effective.delivery_root == "/app/data/delivery"
    assert effective.model_registry == "/app/data/registry"


def test_docker_cli_maps_absolute_host_runtime_roots_into_data_mount(monkeypatch, tmp_path):
    monkeypatch.setenv("MYTV_HOST_DATA_ROOT", str(tmp_path))
    source = BatchConfig(
        incoming_root="data", work_root=str(tmp_path / "runtime" / "work"),
        delivery_root=str(tmp_path / "runtime" / "delivery"),
        model_registry=str(tmp_path / "runtime" / "registry"),
    )

    effective = _runtime_config(source, "/tmp/batch-links")

    assert effective.work_root == "/app/data/runtime/work"
    assert effective.delivery_root == "/app/data/runtime/delivery"
    assert effective.model_registry == "/app/data/runtime/registry"


def test_docker_cli_overrides_paths_and_preserves_batch_options(monkeypatch, tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    runtime = tmp_path / "runtime"
    config = BatchConfig(
        incoming_root="data", work_root="work", delivery_root="delivery", model_registry="registry"
    )
    monkeypatch.setattr(docker_cli, "_path_in_mount", lambda value, *_args, **_kwargs: value)
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    monkeypatch.setattr(docker_cli.tempfile, "mkdtemp", lambda **_kwargs: str(tmp_path / "links"))
    monkeypatch.setattr(Path, "symlink_to", lambda *_args, **_kwargs: None)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    assert docker_cli.main([
        "run-inference", "--config", "./configs/batch.docker.json", "--data-dir", str(raw),
        "--runtime-dir", str(runtime), "--batch-id", "data", "--data-end-at",
        "2025-02-20T23:59:59+07:00", "--model-path", "./data/models/bundle", "--run-id", "retry-22",
    ]) == 0

    args = calls[0]
    config_index = args.index("--config") + 1
    effective = json.loads(Path(args[config_index]).read_text(encoding="utf-8"))
    assert effective["incoming_root"] == str(tmp_path / "links")
    assert effective["work_root"] == str(runtime / "work")
    assert config.incoming_root == "data"
    assert "--data-end-at" in args and "--run-id" in args
    assert args[-4:] == ["--run-id", "retry-22", "--model-path", "./data/models/bundle"]
    assert args[args.index("--model-path") + 1] == "./data/models/bundle"


def test_docker_cli_requires_config_and_data_dir(monkeypatch, capsys):
    monkeypatch.setattr(docker_cli, "_path_in_mount", lambda value, *_args, **_kwargs: value)

    assert docker_cli.main(["prepare-data", "--data-dir", "./data/snapshot"]) == 14
    assert "--config is required" in capsys.readouterr().err
    assert docker_cli.main(["prepare-data", "--config", "./configs/batch.json"]) == 14
    assert "--data-dir is required" in capsys.readouterr().err


def test_docker_cli_defaults_batch_id_to_data_directory_name(monkeypatch, tmp_path):
    raw = tmp_path / "data_new_test"
    raw.mkdir()
    config = BatchConfig(
        incoming_root="data", work_root="data/custom/work", delivery_root="data/custom/delivery",
        model_registry="data/custom/registry",
    )
    monkeypatch.setattr(
        docker_cli,
        "_path_in_mount",
        lambda value, *_args, **_kwargs: f"/app/{value}" if value.startswith("data/") else value,
    )
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    monkeypatch.setattr(docker_cli.tempfile, "mkdtemp", lambda **_kwargs: str(tmp_path / "links"))
    monkeypatch.setattr(Path, "symlink_to", lambda *_args, **_kwargs: None)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    assert docker_cli.main([
        "prepare-data", "--config", "./configs/batch.docker.json", "--data-dir", str(raw)
    ]) == 0

    args = calls[0]
    assert args[args.index("--batch-id") + 1] == "data_new_test"
    effective = json.loads(Path(args[args.index("--config") + 1]).read_text(encoding="utf-8"))
    assert effective["incoming_root"] == str(tmp_path / "links")
    assert effective["work_root"] == "/app/data/custom/work"
    assert effective["delivery_root"] == "/app/data/custom/delivery"
    assert effective["model_registry"] == "/app/data/custom/registry"
