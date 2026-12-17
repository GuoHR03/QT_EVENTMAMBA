"""Present backend results while keeping status traffic out of prediction FPS."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from backend.protocol import LOCAL_TIMING_CONTEXT

from .log_formatter import backend_message
from .performance_metrics import PerformanceMetrics
from .prediction_state import PredictionState
from .ui_log import PredictionLogThrottle


@dataclass(frozen=True)
class InferenceResultPorts:
    predictions: PredictionState
    metrics: Optional[PerformanceMetrics]
    log_throttle: PredictionLogThrottle
    current_mode: Callable[[], str]
    append_log: Callable[[str, Optional[str]], None]
    show_execution: Callable[[str, str], None]


class InferenceResultPresenter:
    def __init__(self, ports: InferenceResultPorts):
        self.ports = ports
        self._execution: Optional[Tuple[str, str]] = None

    def reset_execution(self) -> None:
        self._execution = None
        self.ports.show_execution("执行设备：待确认", "")

    def handle(self, result: object, timestamp: int) -> None:
        ports = self.ports
        prediction = ports.predictions.add_result(result, timestamp, ports.current_mode())
        if prediction is not None and ports.metrics is not None:
            latency = result.get("latency_ms") if isinstance(result, dict) else None
            ports.metrics.record_prediction(latency_ms=latency)
            if isinstance(result, dict) and LOCAL_TIMING_CONTEXT in result:
                ports.metrics.track_overlay(prediction, result[LOCAL_TIMING_CONTEXT])
        # Device changes bypass the prediction log throttle, but are logged
        # only once per transition (including a fresh session after reset).
        if isinstance(result, dict) and result.get("msg_type") in ("STATUS", "PREDICTION"):
            self._update_execution(result.get("execution"))
        if prediction is not None and ports.metrics is None:
            return
        if ports.log_throttle.should_log(result):
            ports.append_log(backend_message(result), None)

    def _update_execution(self, execution: object) -> None:
        if not isinstance(execution, dict):
            return
        provider = execution.get("provider")
        reason = execution.get("fallback_reason", "")
        if provider not in ("CUDAExecutionProvider", "CPUExecutionProvider") or not isinstance(reason, str):
            return
        state = (provider, reason)
        if state == self._execution:
            return
        self._execution = state
        device = "CUDA" if provider == "CUDAExecutionProvider" else "CPU"
        self.ports.show_execution(f"执行设备：{device}", reason)
        if reason:
            self.ports.append_log(f"推理已回退到 CPU：{reason}", "warning")
