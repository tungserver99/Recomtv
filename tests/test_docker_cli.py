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
    ])

    assert calls == [[
        "run-inference", "--config", "/tmp/other.json", "--batch-id", "other",
        "--model-path", "/models/bundle", "--data-end-at", "2025-02-15T23:59:59+07:00",
    ]]


def test_wrapper_resolves_default_make_ready_batch_from_config(monkeypatch):
    config = SimpleNamespace(default_batch_id="data", root=lambda _name: Path("data"))
    monkeypatch.setattr(docker_cli, "load_config", lambda _path: config)
    calls = []
    monkeypatch.setattr(docker_cli.batch_cli, "main", lambda args: calls.append(args) or 0)

    docker_cli.main(["make-ready"])

    assert calls == [[
        "make-ready", "--batch-dir", str(Path("data") / "data"),
        "--config", "/app/config/batch.json",
    ]]
