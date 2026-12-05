from pathlib import Path
from types import SimpleNamespace

import recsys_vnpt.docker_cli as docker_cli


def test_wrapper_adds_config_and_default_batch_id(monkeypatch):
    config = SimpleNamespace(default_batch_id="data", root=lambda name: Path("data"))
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    assert docker_cli.main(["run-retrain"]) == 0
    assert calls == [["run-retrain", "--config", "/app/config/batch.json", "--batch-id", "data"]]


def test_wrapper_preserves_explicit_config_batch_id_and_job_options(monkeypatch):
    config = SimpleNamespace(default_batch_id="data", root=lambda name: Path("incoming"))
    monkeypatch.setattr(docker_cli, "load_config", lambda path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main([
        "run-inference", "--config", "/tmp/other.json", "--batch-id", "other",
        "--model-path", "/models/bundle", "--data-end-at", "2025-02-15T23:59:59+07:00",
        "--run-id", "retry-22",
    ])

    assert calls == [[
        "run-inference", "--config", "/tmp/other.json", "--batch-id", "other",
        "--model-path", "/models/bundle", "--data-end-at", "2025-02-15T23:59:59+07:00",
        "--run-id", "retry-22",
    ]]


def test_wrapper_resolves_default_make_ready_batch_from_config(monkeypatch):
    config = SimpleNamespace(default_batch_id="data", root=lambda _name: Path("data"))
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main(["make-ready", "--batch-id", "data"])

    assert calls == [[
        "make-ready", "--batch-dir", str(Path("data") / "data"),
    ]]


def test_make_ready_uses_explicit_config_without_forwarding_it_to_batch_cli(monkeypatch):
    config = SimpleNamespace(default_batch_id="data", root=lambda _name: Path("/app/data"))
    loaded = []
    calls = []
    monkeypatch.setattr(docker_cli, "load_config", lambda path: loaded.append(path) or config)
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main(["make-ready", "--config", "/app/config/custom.json", "--batch-id", "daily"])

    assert loaded == ["/app/config/custom.json"]
    assert calls == [["make-ready", "--batch-dir", str(Path("/app/data") / "daily")]]


def test_mounted_batch_id_is_default_for_wrapper_commands(monkeypatch):
    config = SimpleNamespace(default_batch_id="data", root=lambda _name: Path("/app/data"))
    monkeypatch.setenv("MYTV_BATCH_ID", "snapshot")
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main(["make-ready"])

    assert calls == [["make-ready", "--batch-dir", str(Path("/app/data") / "snapshot")]]


def test_wrapper_supports_bootstrap_profile_registry(monkeypatch):
    config = SimpleNamespace(default_batch_id="data")
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main([
        "bootstrap-profile-registry",
        "--source-config", "/app/configs/source.json",
        "--batch-id", "snapshot",
    ])

    assert calls == [[
        "bootstrap-profile-registry",
        "--config", "/app/config/batch.json",
        "--batch-id", "snapshot",
        "--source-config", "/app/configs/source.json",
    ]]


def test_model_path_relative_to_runtime_is_mapped_to_container(monkeypatch, tmp_path):
    runtime = tmp_path / "runtime"
    config = SimpleNamespace(default_batch_id="data", root=lambda _name: runtime / "work")
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main(["run-inference", "--model-path", "work/models/bundle"])

    assert calls == [[
        "run-inference", "--config", "/app/config/batch.json", "--batch-id", "data",
        "--model-path", str(runtime / "work/models/bundle"),
    ]]


def test_model_path_absolute_host_path_is_mapped_from_runtime_mount(monkeypatch, tmp_path):
    host_runtime = tmp_path / "host-runtime"
    container_runtime = Path("/app/data/gxep_docker_runtime")
    config = SimpleNamespace(default_batch_id="data", root=lambda _name: container_runtime / "work")
    monkeypatch.setenv("MYTV_RUNTIME_DIR_HOST", str(host_runtime))
    monkeypatch.setenv("MYTV_RUNTIME_DIR_CONTAINER", "/app/data/gxep_docker_runtime")
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main(["run-inference", "--model-path", str(host_runtime / "work/models/bundle")])

    assert calls[0][-2:] == [
        "--model-path", "/app/data/gxep_docker_runtime/work/models/bundle",
    ]


def test_batch_id_must_match_compose_mounted_batch(monkeypatch, capsys):
    config = SimpleNamespace(default_batch_id="data")
    monkeypatch.setenv("MYTV_BATCH_ID", "snapshot")
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    assert docker_cli.main(["prepare-data", "--batch-id", "other"]) == 14
    assert calls == []
    assert 'does not match the mounted input batch' in capsys.readouterr().err
