from dataclasses import fields
from pathlib import Path

from recsys_vnpt.batch_contracts import BatchConfig, load_config


def test_docker_config_keeps_flexible_demo_settings_and_external_runtime_roots():
    demo = load_config(Path("configs/batch.gxep.production.demo.json"))
    docker = load_config(Path("configs/batch.docker.json"))

    external_roots = {"incoming_root", "work_root", "delivery_root", "model_registry", "device"}
    for item in fields(BatchConfig):
        if item.name not in external_roots:
            assert getattr(docker, item.name) == getattr(demo, item.name)

    assert docker.default_batch_id == "data"
    assert docker.incoming_root == "data"
    assert docker.work_root == "data/gxep_docker_runtime/work"
    assert docker.delivery_root == "data/gxep_docker_runtime/delivery"
    assert docker.model_registry == "data/gxep_docker_runtime/model_registry"
    assert docker.inference_history_days is None
    assert docker.time_train == 72
    assert docker.time_valid == 72
    assert docker.time_test == 24
    assert docker.prepare_watch_mode == "recent"
    assert docker.prepare_watch_lookback_days is None
    assert docker.prepare_feature_warmup_hours == 0
    assert docker.prepare_partition_late_days == 1
    assert docker.profile_registry_mode == "existing_or_bootstrap"
    assert docker.profile_selection == "mapped_all"
    assert docker.label_fit_policy == "pre_test"
    assert docker.max_profiles == 0
    assert docker.execution_device == demo.execution_device == "cuda"


def test_compose_defaults_to_gpu_and_mounts_batch_and_runtime_by_id():
    compose = Path("compose.yaml").read_text(encoding="utf-8")

    assert "target: /app/data/${BATCH_ID:-data}" in compose
    assert "target: /app/data/gxep_docker_runtime" in compose
    assert "capabilities: [gpu]" in compose
    assert "MYTV_RUNTIME_DIR_CONTAINER: /app/data/gxep_docker_runtime" in compose


def test_dockerfile_compiles_sources_and_copies_only_bytecode_to_runtime():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

    assert "python -m compileall -b" in dockerfile
    assert "find /app/recsys_vnpt -type f -name '*.py' -delete" in dockerfile
    assert "COPY --from=bytecode /app/recsys_vnpt/ /app/recsys_vnpt/" in dockerfile
    assert "COPY recsys_vnpt/" not in dockerfile.split("FROM python:3.13-slim AS runtime", 1)[1]
