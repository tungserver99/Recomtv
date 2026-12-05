from pathlib import Path

from recsys_vnpt.batch_contracts import load_config
from recsys_vnpt.batch_runner import required_prepare_history_hours
from recsys_vnpt.temporal import derive_relative_temporal_windows


def test_prepare_history_is_temporal_span_plus_explicit_feature_warmup(tmp_path):
    roots = {name: str(tmp_path / name) for name in (
        "incoming_root", "work_root", "delivery_root", "model_registry"
    )}
    from recsys_vnpt.batch_contracts import BatchConfig

    config = BatchConfig(
        **roots,
        time_train=10,
        time_valid=5,
        time_test=2,
        prepare_watch_mode="recent",
        prepare_feature_warmup_hours=7,
    )

    assert required_prepare_history_hours(config) == 44


def test_feature_horizons_do_not_expand_recent_prepare_history(tmp_path):
    from recsys_vnpt.batch_contracts import BatchConfig

    roots = {name: str(tmp_path / name) for name in (
        "incoming_root", "work_root", "delivery_root", "model_registry"
    )}
    config = BatchConfig(
        **roots,
        time_train=72,
        time_valid=72,
        time_test=24,
        prepare_watch_mode="recent",
        prepare_feature_warmup_hours=0,
        feature_recent_hours=72,
        feature_long_hours=900,
    )

    assert config.feature_window_hours == (72, 900)
    assert required_prepare_history_hours(config) == 312


def test_production_demo_config_uses_temporal_span_without_implicit_feature_warmup():
    config_path = Path("configs/batch.gxep.production.demo.json")
    config = load_config(config_path)

    assert (config.time_train, config.time_valid, config.time_test) == (72, 72, 24)
    assert 3 * config.time_train + config.time_valid + config.time_test == 312
    windows = derive_relative_temporal_windows(
        "2025-02-20T23:59:10", config.time_train, config.time_valid, config.time_test
    )
    assert [window.name for window in windows] == [
        "train_1", "train_2", "train_3", "validation", "test"
    ]
    actual_window_ns = sum(
        (window.label_end - window.label_start).value
        for window in windows
    )
    assert abs(actual_window_ns - 312 * 3600 * 1_000_000_000) <= 10
    assert config.prepare_watch_mode == "recent"
    assert config.prepare_feature_warmup_hours == 0
    assert config.label_fit_policy == "pre_test"
    assert config.feature_window_hours == (72, 312)
    assert required_prepare_history_hours(config) == 312
    assert config.inference_history_days is None


def test_recent_flexible_config_and_full_history_comparison():
    recent = load_config(Path("configs/batch.gxep.flex.test.json"))
    full = load_config(Path("configs/batch.gxep.flex.full-test.json"))

    assert recent.prepare_watch_mode == "recent"
    assert recent.prepare_watch_lookback_days is None
    assert recent.inference_history_days is None
    assert full.prepare_watch_mode == "full"
    assert full.inference_history_days is None


def test_production_demo_delivery_stage_fits_legacy_windows_path_limit():
    from recsys_vnpt.export import production_output_names

    config = load_config(Path("configs/batch.gxep.production.demo.json"))
    generation = (
        f".data_new_test_{'f' * 32}_20261203T045954Z.stage"
    )
    homepage = production_output_names("all", "20261201")["homepage"]
    output_path = config.root("delivery_root") / "generations" / generation / homepage

    assert len(str(output_path)) < 260
