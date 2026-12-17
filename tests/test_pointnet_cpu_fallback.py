import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from backend.pointnet_predictors import PointNetOnnxEllipsePredictor, METADATA_KEY


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    state = {"sessions": [], "fail_create": set(), "fail_run": set()}
    metadata = {
        "schema_version": 1, "mode": "ellipse", "label": "test",
        "checkpoint": "test.pth", "sampling": "none", "output": "direct",
        "input": {"shape": [1, 3, 1024], "channels": ["t", "x", "y"],
                  "time_scale": .1, "spatial": "normalized"},
    }
    state["metadata"] = metadata
    state["output"] = np.array([[.5, .5, .1, .05, 0]], dtype=np.float32)

    class Session:
        def __init__(self, path, sess_options, providers):
            self.provider = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
            self.feeds = []
            state["sessions"].append(self)
            if self.provider in state["fail_create"]:
                raise RuntimeError(self.provider + " initialization failed")

        def get_providers(self):
            return [self.provider]

        def disable_fallback(self):
            self.fallback_disabled = True

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={METADATA_KEY: json.dumps(metadata)})

        def get_inputs(self):
            return [SimpleNamespace(name="events", shape=[1, 3, 1024], type="tensor(float)")]

        def get_outputs(self):
            width = 1024 if metadata["output"] == "vsa" else 5
            return [SimpleNamespace(shape=[1, width], type="tensor(float)")]

        def run(self, names, feeds):
            self.feeds.append(feeds)
            if self.provider in state["fail_run"]:
                raise RuntimeError(self.provider + " execution failed")
            return [state["output"]]

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        SessionOptions=SimpleNamespace, InferenceSession=Session,
    ))
    monkeypatch.setattr("backend.windows_onnx_runtime.prepare_windows_cuda_runtime", lambda: [])
    return model, state


def test_missing_cuda_dll_still_loads_and_predicts_on_cpu(runtime, monkeypatch):
    model, state = runtime

    def missing_dll():
        raise OSError("CUDA DLL not found")

    monkeypatch.setattr("backend.windows_onnx_runtime.prepare_windows_cuda_runtime", missing_dll)
    predictor = PointNetOnnxEllipsePredictor(model)
    assert [session.provider for session in state["sessions"]] == ["CPUExecutionProvider"]
    assert "CUDA DLL not found" in predictor.load_message
    assert len(predictor.predict(np.zeros((1024, 3), np.float32))) == 5


def test_missing_cuda_provider_reports_reason_and_cpu_device(runtime, monkeypatch):
    model, _ = runtime
    monkeypatch.setattr(sys.modules["onnxruntime"], "get_available_providers",
                        lambda: ["CPUExecutionProvider"])
    predictor = PointNetOnnxEllipsePredictor(model)
    assert predictor.execution_info["provider"] == "CPUExecutionProvider"
    assert "not available" in predictor.execution_info["fallback_reason"]


@pytest.mark.parametrize("error_type", [ValueError, TypeError, "InvalidArgument", "InvalidGraph"])
def test_invalid_input_or_model_does_not_trigger_cpu_fallback(runtime, monkeypatch, error_type):
    model, state = runtime
    if isinstance(error_type, str):
        exception_type = type(error_type, (Exception,), {})
        monkeypatch.setattr(sys.modules["onnxruntime"], "capi", SimpleNamespace(
            onnxruntime_pybind11_state=SimpleNamespace(**{error_type: exception_type}),
        ), raising=False)
    else:
        exception_type = error_type
    predictor = PointNetOnnxEllipsePredictor(model)

    def fail(*args):
        raise exception_type("invalid model input")

    monkeypatch.setattr(predictor.session, "run", fail)
    with pytest.raises(exception_type, match="invalid model input"):
        predictor.predict(np.zeros((1024, 3), np.float32))
    assert len(state["sessions"]) == 1
    assert predictor.execution_info == {"provider": "CUDAExecutionProvider", "fallback_reason": ""}


@pytest.mark.parametrize("stage", ["fail_create", "fail_run"])
def test_cuda_session_or_warmup_failure_retries_on_cpu(runtime, stage):
    model, state = runtime
    state[stage].add("CUDAExecutionProvider")
    predictor = PointNetOnnxEllipsePredictor(model)
    assert predictor.session.get_providers() == ["CPUExecutionProvider"]
    assert predictor.cpu_fallback_reason is not None


def test_later_cuda_failure_retries_identical_feeds_once(runtime):
    model, state = runtime
    predictor = PointNetOnnxEllipsePredictor(model)
    cuda = predictor.session
    state["fail_run"].add("CUDAExecutionProvider")
    events = np.random.default_rng(7).random((1024, 3), dtype=np.float32)
    predictor.predict(events)
    assert predictor.session.get_providers() == ["CPUExecutionProvider"]
    assert predictor.session.feeds[-1] is cuda.feeds[-1]
    assert cuda.fallback_disabled and predictor.session.fallback_disabled
    assert predictor.execution_info["provider"] == "CPUExecutionProvider"
    assert "execution failed" in predictor.execution_info["fallback_reason"]
    predictor.predict(events)
    assert len(state["sessions"]) == 2


def test_stage_timings_include_cpu_recovery_and_reset_each_prediction(runtime, monkeypatch):
    monkeypatch.setenv("UI_EVENT_PERFORMANCE", "1")
    model, state = runtime
    predictor = PointNetOnnxEllipsePredictor(model)
    ticks = iter([1.0, 2.0, 2.025, 3.0, 3.005])
    monkeypatch.setattr("backend.pointnet_predictors.time.perf_counter", lambda: next(ticks))
    state["fail_run"].add("CUDAExecutionProvider")
    predictor.predict(np.zeros((1024, 3), np.float32))
    assert predictor.last_stage_ms == pytest.approx({"sampling": 0.0, "model": 25.0, "decode": 5.0})
    assert predictor.session.get_providers() == ["CPUExecutionProvider"]
    first = predictor.last_stage_ms
    ticks = iter([4.0, 5.0, 5.001, 6.0, 6.002])
    predictor.predict(np.zeros((1024, 3), np.float32))
    assert predictor.last_stage_ms == pytest.approx({"sampling": 0.0, "model": 1.0, "decode": 2.0})
    assert predictor.last_stage_ms is not first


def test_both_providers_failing_preserves_diagnostic(runtime):
    model, state = runtime
    state["fail_create"].update(["CUDAExecutionProvider", "CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDA failed.*CPU fallback failed"):
        PointNetOnnxEllipsePredictor(model)


def test_cpu_execution_failure_does_not_retry_forever(runtime):
    model, state = runtime
    state["fail_create"].add("CUDAExecutionProvider")
    predictor = PointNetOnnxEllipsePredictor(model)
    state["fail_run"].add("CPUExecutionProvider")
    with pytest.raises(RuntimeError, match="CPUExecutionProvider execution failed"):
        predictor.predict(np.zeros((1024, 3), np.float32))
    assert len(state["sessions"]) == 2


@pytest.mark.parametrize("mode", ["basic", "complete"])
def test_vsa_predictor_reuses_its_decoder_after_model_loading(runtime, monkeypatch, mode):
    model, state = runtime
    matrix = np.random.default_rng(7).normal(size=(2, 512)).astype(np.float32)
    state["metadata"].update(output="vsa", encoding={
        "matrix": matrix.tolist(), "mode": mode, "bessel_scale": 4,
    })
    phase = np.array([[.3, .6]], np.float32) @ matrix
    state["output"] = np.concatenate((np.cos(phase)*.97, np.sin(phase)*.97), axis=1)
    predictor = PointNetOnnxEllipsePredictor(model)

    def recomputation_is_a_regression(*args, **kwargs):
        raise AssertionError("model-owned pseudoinverses must be reused")

    monkeypatch.setattr(np.linalg, "pinv", recomputation_is_a_regression)
    for _ in range(3):
        result = predictor.predict(np.zeros((1024, 3), np.float32))
        np.testing.assert_allclose(result[:2], [.3, .6], atol=1e-6)
