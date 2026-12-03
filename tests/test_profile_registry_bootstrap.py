import pandas as pd

from recsys_vnpt import batch_runner
from recsys_vnpt.batch_contracts import BatchConfig


def test_registry_bootstrap_copies_known_mapping_and_preserves_profile_ids(tmp_path, monkeypatch):
    roots = {name: str(tmp_path / name) for name in ("incoming_root", "work_root", "delivery_root", "model_registry")}
    config = BatchConfig(**roots)
    source_work = tmp_path / "source_work"
    artifact = source_work / "artifact"
    canonical = artifact / "canonical" / "all"
    canonical.mkdir(parents=True)
    pd.DataFrame({"profile_id": ["p1", "p2"], "username": ["same-user", "same-user"], "member_id": ["m", "m"]}).to_parquet(
        canonical / "profile_mapping.parquet", index=False
    )
    source_manifest = type("Manifest", (), {"fingerprint": "fp"})()
    source_manifest.batch_id = "batch"
    manifest_path = source_work / "prepared_datasets" / "batch" / "artifact.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        '{"status":"READY","input_fingerprint":"fp","batch_id":"batch",'
        '"artifact_root":"artifact","prepared_at":"2025-01-01",'
            '"preparation_config":{"domain":"all","include_behavior":false,'
            '"time_train":24,"time_valid":null,"time_test":24}}'
    )
    roots = {name: str(tmp_path / name) for name in ("incoming_root", "delivery_root", "model_registry")}
    roots["work_root"] = str(source_work)
    source_config = BatchConfig(**roots)
    monkeypatch.setattr("recsys_vnpt.batch_contracts.load_and_validate_ready", lambda *args, **kwargs: source_manifest)
    result = batch_runner.bootstrap_profile_registry(config, source_config, "batch")
    mapping = pd.read_parquet(result["registry"])

    assert result["profiles"] == 2
    assert mapping["profile_id"].tolist() == ["p1", "p2"]
