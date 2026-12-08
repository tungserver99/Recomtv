"""Both gradient-boosting backends, and the GPU fallback the XGBoost one relies on."""

import json
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import recsys_vnpt.batch_runner as runner
from recsys_vnpt import gbdt
from recsys_vnpt.batch_contracts import BatchConfig, BatchError
from recsys_vnpt.export import read_current_delivery
from recsys_vnpt.output_validation import validate_client_output
from recsys_vnpt.scorer_bundle import BundleError, load_bundle, promoted_bundle
from recsys_vnpt.smoke_fixture import write_smoke_batch

HEAD = dict(seed=42, learning_rate=0.06, max_iter=60, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0)


def _data(rows: int = 4_000):
    rng = np.random.default_rng(0)
    x = rng.random((rows, 4), dtype=np.float32)
    x[:, 0] = rng.integers(0, 12, rows)
    x[rng.random(rows) < 0.05, 0] = np.nan  # a category the model never saw
    y = (np.nan_to_num(x[:, 0]) % 3 == 0) + x[:, 1]
    return x, y.astype(np.float32), np.where(y > 1, 3.0, 1.0).astype(np.float32)


@pytest.mark.parametrize("backend", gbdt.GBDT_BACKENDS)
def test_each_backend_learns_categorical_and_numeric_signal(backend):
    x, y, weights = _data()
    head = gbdt.make_head(backend, "cpu", [True, False, False, False], **HEAD)
    head.fit(x, y, sample_weight=weights)
    predicted = head.predict(x)
    assert head.n_iter_ >= 1
    assert np.isfinite(predicted).all()
    assert np.corrcoef(predicted, y)[0, 1] > 0.8


def test_the_sklearn_head_keeps_the_production_configuration():
    head = gbdt.make_head("sklearn", "auto", [True, False], **HEAD)
    params = head.get_params()
    assert params["loss"] == "squared_error" and params["early_stopping"] is True
    assert (params["validation_fraction"], params["n_iter_no_change"], params["random_state"]) == (0.1, 8, 42)
    assert params["categorical_features"] == [True, False]


def test_xgboost_training_is_deterministic():
    x, y, weights = _data()
    first = gbdt.make_head("xgboost", "cpu", [True, False, False, False], **HEAD).fit(x, y, weights)
    second = gbdt.make_head("xgboost", "cpu", [True, False, False, False], **HEAD).fit(x, y, weights)
    assert np.array_equal(first.predict(x), second.predict(x))


def test_xgboost_heads_share_one_prediction_matrix_and_match_individual_predictions(monkeypatch):
    import xgboost as xgb

    x, y, weights = _data(256)
    heads = {
        "completion_gain": gbdt.make_head(
            "xgboost", "cpu", [True, False, False, False],
            **{**HEAD, "max_iter": 8, "min_samples_leaf": 4},
        ).fit(x, y, weights),
        "watch_time_gain": gbdt.make_head(
            "xgboost", "cpu", [True, False, False, False],
            **{**HEAD, "max_iter": 8, "min_samples_leaf": 4},
        ).fit(x, y * 2, weights),
    }
    expected = {
        name: head.model.predict(x, iteration_range=(0, head.n_iter_))
        for name, head in heads.items()
    }
    real_dmatrix = xgb.DMatrix
    calls = []

    def counting_dmatrix(data, **kwargs):
        calls.append((data, kwargs))
        return real_dmatrix(data, **kwargs)

    monkeypatch.setattr(xgb, "DMatrix", counting_dmatrix)
    actual = gbdt.predict_heads(heads, x)

    assert len(calls) == 1
    assert calls[0][1]["feature_types"] == ["c", "q", "q", "q"]
    assert np.isnan(calls[0][0]).any()
    for name in heads:
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-7)


def test_cuda_heads_share_one_gpu_input_and_keep_iteration_ranges(monkeypatch):
    conversions = []
    predictions = []

    class DeviceArray:
        def __init__(self, values):
            self.values = np.asarray(values)
            self.__cuda_array_interface__ = {"version": 3}

    class FakeCupy:
        float32 = np.float32

        @staticmethod
        def asarray(values, dtype):
            result = DeviceArray(np.asarray(values, dtype=dtype))
            conversions.append(result)
            return result

        @staticmethod
        def asnumpy(values):
            return np.asarray(values)

    class Booster:
        def __init__(self, value):
            self.value = value

        def num_boosted_rounds(self):
            return self.value

        def inplace_predict(self, data, **kwargs):
            predictions.append((self, data, kwargs))
            return np.full(data.values.shape[0], self.value, dtype=np.float32)

    class Model:
        def __init__(self, value):
            self.booster = Booster(value)
            self.params = []

        def set_params(self, **params):
            self.params.append(params)

        def get_booster(self):
            return self.booster

    monkeypatch.setattr(gbdt, "cuda_available", lambda: True)
    monkeypatch.setitem(sys.modules, "cupy", FakeCupy)
    heads = {
        name: gbdt.XGBoostHead([True, False], "cuda", **HEAD)
        for name in ("completion_gain", "watch_time_gain")
    }
    heads["completion_gain"].model = Model(4)
    heads["watch_time_gain"].model = Model(7)

    actual = gbdt.predict_heads(
        heads, np.array([[1.0, 2.0], [np.nan, 3.0]], dtype=np.float32)
    )

    assert len(conversions) == 1
    assert predictions[0][1] is predictions[1][1] is conversions[0]
    assert [call[2]["iteration_range"] for call in predictions] == [(0, 4), (0, 7)]
    assert all(call[2]["validate_features"] for call in predictions)
    assert all(call[2]["missing"] is np.nan or np.isnan(call[2]["missing"]) for call in predictions)
    np.testing.assert_array_equal(actual["completion_gain"], [4.0, 4.0])
    np.testing.assert_array_equal(actual["watch_time_gain"], [7.0, 7.0])
    gbdt.predict_heads(heads, np.ones((1, 2), dtype=np.float32))
    assert len(conversions) == 2
    assert all(len(head.model.params) == 1 for head in heads.values())


@pytest.mark.skipif(not gbdt.cuda_available(), reason="XGBoost CUDA is unavailable")
def test_cuda_xgboost_prediction_matches_cpu_on_synthetic_categorical_data():
    x, y, weights = _data(256)
    head = gbdt.make_head(
        "xgboost", "cpu", [True, False, False, False],
        **{**HEAD, "max_iter": 8, "min_samples_leaf": 4},
    ).fit(x, y, weights)
    expected = head.model.predict(x, iteration_range=(0, head.n_iter_))
    head.device = "cuda"

    actual = head.predict(x)
    booster_config = json.loads(head.model.get_booster().save_config())

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    assert booster_config["learner"]["generic_param"]["device"].startswith("cuda")


@pytest.mark.skipif(
    importlib.util.find_spec("cupy") is None or not gbdt.cuda_available(),
    reason="CuPy or XGBoost CUDA is unavailable",
)
def test_cupy_inplace_prediction_matches_cpu_with_categorical_and_missing_values():
    x, y, weights = _data(256)
    head = gbdt.make_head(
        "xgboost", "cpu", [True, False, False, False],
        **{**HEAD, "max_iter": 8, "min_samples_leaf": 4},
    ).fit(x, y, weights)
    expected = head.model.predict(x, iteration_range=(0, head.n_iter_))
    head.device = "cuda"

    actual = head.predict(x)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_a_gpu_request_without_a_gpu_fails_training_and_serving(monkeypatch):
    monkeypatch.setattr(gbdt, "cuda_available", lambda: False)
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        gbdt.resolve_device("cuda", strict=True)

    class DummyModel:
        def set_params(self, **_kwargs):
            return self

        def get_booster(self):
            return self

        def num_boosted_rounds(self):
            return 1

    fitted = gbdt.XGBoostHead([True], "cuda", **HEAD)
    fitted.model = DummyModel()
    with pytest.raises(RuntimeError, match="no CUDA GPU"):
        fitted.predict(np.zeros((1, 1), dtype=np.float32))
    assert gbdt.resolve_device("auto", strict=True) == "cpu"


def test_unknown_backend_or_device_is_refused():
    with pytest.raises(ValueError):
        gbdt.make_head("lightgbm", "cpu", [False], **HEAD)
    with pytest.raises(ValueError):
        gbdt.make_head("sklearn", "tpu", [False], **HEAD)
    with pytest.raises(BatchError):
        BatchConfig("i", "w", "d", "m", gbdt_backend="lightgbm")


def _gate_passes(monkeypatch) -> None:
    """The plumbing under test is retrain -> promote -> serve. Whether XGBoost
    beats the hand-built ordering is measured on the full data: on the 30
    synthetic profiles the hand-built ordering is already near its ceiling and
    either backend lands within noise of it."""
    real = runner.retrain_gate

    def gate(*args, **kwargs):
        return {**real(*args, **kwargs), "passed": True}

    monkeypatch.setattr(runner, "retrain_gate", gate)


def _xgboost_config(tmp_path, device: str) -> BatchConfig:
    return BatchConfig(
        incoming_root=str(tmp_path / "incoming"),
        work_root=str(tmp_path / "work"),
        delivery_root=str(tmp_path / "delivery"),
        model_registry=str(tmp_path / "registry"),
        min_free_bytes=0,
        input_wait_seconds=0,
        num_shards=2,
        gbdt_backend="xgboost",
        gbdt_device=device,
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not gbdt.cuda_available(), reason="no CUDA GPU"))],
)
def test_the_batch_retrains_and_serves_with_xgboost(tmp_path, device, monkeypatch):
    _gate_passes(monkeypatch)
    write_smoke_batch(tmp_path / "incoming", "b1")
    config = _xgboost_config(tmp_path, device)

    retrained = runner.run_retrain_batch(config, "b1")
    assert retrained["status"] == "promoted"
    bundle = promoted_bundle(config.model_registry)
    manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    assert manifest["rule_scorer"]["rule_scorer_backend"] == "xgboost"
    assert manifest["content_scorer"]["content_scorer_device"] == device
    assert manifest["libraries"]["xgboost"]

    report = runner.run_inference_batch(config, "b1")
    assert report["status"] == "published"
    current = read_current_delivery(config.delivery_root)
    directory = Path(current["directory"])
    names = sorted(name for name in current["files"] if name.startswith("f_"))
    validation = validate_client_output(
        json.loads((directory / names[0]).read_text(encoding="utf-8")),
        (directory / names[1]).read_text(encoding="utf-8"),
        config=config.assembly,
    )
    assert validation.passed, validation.errors[:3]


def test_a_bundle_from_another_xgboost_release_is_refused(tmp_path, monkeypatch):
    _gate_passes(monkeypatch)
    write_smoke_batch(tmp_path / "incoming", "b1")
    config = _xgboost_config(tmp_path, "cpu")
    runner.run_retrain_batch(config, "b1")
    bundle = promoted_bundle(config.model_registry)
    monkeypatch.setattr("recsys_vnpt.scorer_bundle._xgboost_version", lambda: "0.0.0")
    with pytest.raises(BundleError, match="xgboost"):
        load_bundle(bundle)
