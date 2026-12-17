import pytest

from app.inference_result_presenter import InferenceResultPorts, InferenceResultPresenter
from app.performance_metrics import PerformanceMetrics
from app.prediction_state import PredictionState
from app.ui_log import PredictionLogThrottle


def presenter(*, diagnostics=True):
    metrics = PerformanceMetrics(clock=lambda: 0.0)
    predictions = PredictionState()
    logs, display = [], []
    handler = InferenceResultPresenter(InferenceResultPorts(
        predictions=predictions, metrics=metrics if diagnostics else None,
        log_throttle=PredictionLogThrottle(interval_s=60.0, clock=lambda: 0.0),
        current_mode=lambda: "center",
        append_log=lambda text, level: logs.append((text, level)),
        show_execution=lambda text, reason: display.append((text, reason)),
    ))
    return handler, metrics, predictions, logs, display


@pytest.mark.parametrize("message", [
    {"msg_type": "STATUS", "message": "configured"},
    {"msg_type": "ERROR", "message": "device failed"},
    {"msg_type": "READY", "status": "READY"},
    {"msg_type": "PREDICTION", "values": []},
    {"msg_type": "PREDICTION", "values": [float("nan"), .5]},
    {"msg_type": "PREDICTION", "values": [True, .5]},
    {"msg_type": "PREDICTION", "values": [.2, .3, .4]},
    "communication failed",
])
def test_status_errors_and_invalid_predictions_do_not_inflate_fps(message):
    handler, metrics, predictions, logs, _ = presenter()
    handler.handle(message, 100)
    assert metrics.snapshot(now=1.0).prediction_count == 0
    assert predictions.buffer == {}
    assert logs


def test_display_without_metrics_keeps_predictions_device_and_errors():
    handler, _, predictions, logs, display = presenter(diagnostics=False)
    handler.handle({"msg_type": "PREDICTION", "values": [.2, .3],
                    "execution": {"provider": "CUDAExecutionProvider"}}, 100)
    assert predictions.match_frame(100) is not None
    assert display and not logs
    handler.handle({"msg_type": "ERROR", "message": "failed"}, 101)
    assert logs


def test_first_overlay_timing_counts_equal_predictions_once_each():
    from backend.protocol import LOCAL_TIMING_CONTEXT

    handler, metrics, predictions, _, _ = presenter()
    for timestamp in (100, 200):
        handler.handle({"msg_type": "PREDICTION", "values": [.2, .3],
                        LOCAL_TIMING_CONTEXT: -0.025}, timestamp)
        sample = predictions.match_frame(timestamp)
        metrics.record_overlay(sample)
        metrics.record_overlay(sample)
        predictions.clear()
    snapshot = metrics.snapshot(now=1.0)
    assert snapshot.overlay_count == 2
    assert snapshot.overlay_p95_ms == snapshot.overlay_p99_ms == 25
    assert metrics.snapshot(now=6.0).overlay_count == 0


def test_valid_prediction_preserves_buffer_latency_and_prediction_count():
    handler, metrics, predictions, _, _ = presenter()
    handler.handle({"msg_type": "PREDICTION", "values": [.2, .3],
                    "mode": "center", "latency_ms": {"inference": 5.0}}, 100)
    snapshot = metrics.snapshot(now=1.0)
    assert snapshot.prediction_count == 1
    assert snapshot.prediction_fps == 1.0
    assert snapshot.inference_p95_ms == 5.0
    assert predictions.buffer[100].values == (.2, .3)


def test_fallback_updates_display_even_when_prediction_logging_is_throttled():
    handler, metrics, _, logs, display = presenter()
    prediction = {"msg_type": "PREDICTION", "values": [.2, .3], "mode": "center"}
    handler.handle(dict(prediction, execution={"provider": "CUDAExecutionProvider", "fallback_reason": ""}), 100)
    fallback = {"provider": "CPUExecutionProvider", "fallback_reason": "device lost"}
    handler.handle(dict(prediction, execution=fallback), 200)
    handler.handle(dict(prediction, execution=fallback), 300)
    assert display[-1] == ("执行设备：CPU", "device lost")
    assert len(display) == 2
    assert sum(level == "warning" for _, level in logs) == 1
    assert metrics.snapshot(now=1.0).prediction_count == 3


def test_config_status_reports_device_before_first_prediction_and_reset_clears_it():
    handler, metrics, _, logs, display = presenter()
    status = {"msg_type": "STATUS", "message": "configured",
              "execution": {"provider": "CPUExecutionProvider", "fallback_reason": "CUDA unavailable"}}
    handler.handle(status, 0)
    assert display[-1] == ("执行设备：CPU", "CUDA unavailable")
    assert metrics.snapshot(now=1.0).prediction_count == 0
    handler.reset_execution()
    assert display[-1] == ("执行设备：待确认", "")
    handler.handle(status, 0)
    assert sum(level == "warning" for _, level in logs) == 2


def test_response_without_execution_metadata_remains_supported():
    handler, metrics, _, _, display = presenter()
    handler.handle({"msg_type": "PREDICTION", "values": [.2, .3]}, 100)
    assert metrics.snapshot(now=1.0).prediction_count == 1
    assert display == []
