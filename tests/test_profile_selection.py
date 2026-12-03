import pandas as pd

from recsys_vnpt import batch_runner


def test_mapped_all_uses_mapping_without_reading_history(tmp_path, monkeypatch):
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    pd.DataFrame({"profile_id": ["old", "recent", "cold"]}).to_parquet(
        canonical / "profile_mapping.parquet", index=False
    )
    monkeypatch.setattr(batch_runner, "data_artifact_path", lambda *args, **kwargs: canonical)

    def should_not_read(*args, **kwargs):
        raise AssertionError("mapped_all must not scan interactions to choose profiles")

    monkeypatch.setattr("recsys_vnpt.prepare._read_canonical_interactions", should_not_read)
    assert batch_runner._profile_ids("all", profile_selection="mapped_all") == ["cold", "old", "recent"]
