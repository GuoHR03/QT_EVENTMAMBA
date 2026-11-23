"""Coordinate asynchronous inference operations outside the main window."""

from dataclasses import dataclass
from typing import Callable, Optional

from PyQt6.QtCore import QObject

from backend.lifecycle import (
    STATE_ERROR,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPING,
)

from .display_names import MODE_DISPLAY_NAMES
from .controller_ports import InferenceController
from .inference_operation import InferenceOperationThread
from .inference_operation_state import (
    INFERENCE_CLEANUP,
    INFERENCE_CLOSE,
    INFERENCE_RESTART,
    INFERENCE_START,
    INFERENCE_STOP,
    InferenceOperationState,
    inference_operation_action,
)
from .prediction_state import PredictionState
from .settings import AppSettings
from .shutdown_coordinator import ApplicationShutdownCoordinator
from .view_state import MainViewState


@dataclass(frozen=True)
class InferenceUiPorts:
    parent: QObject
    controller: InferenceController
    view_state: MainViewState
    predictions: PredictionState
    settings: AppSettings
    append_log: Callable[[str, str], None]
    set_prediction_mode_controls_enabled: Callable[[bool], None]
    set_window_enabled: Callable[[bool], None]
    start_health_timer: Callable[[], None]
    begin_close_cleanup: Callable[[], None]
    complete_close: Callable[[], None]
    choose_weights_file: Callable[[], Optional[str]]
    shutdown: Optional[ApplicationShutdownCoordinator] = None
    stop_network_async: Optional[Callable] = None


class InferenceOperationCoordinator:
    """Own worker callbacks and recovery ordering for inference operations."""

    def __init__(self, ports: InferenceUiPorts, state=None, worker_factory=None, defer=None):
        self.ports = ports
        self.controller = ports.controller
        self.view_state = ports.view_state
        self.predictions = ports.predictions
        self.state = state or InferenceOperationState()
        self.worker_factory = worker_factory or InferenceOperationThread
        self.defer = defer or _defer_to_qt_event_loop
        self._network_stop_pending = False

    @property
    def busy(self):
        # Busy lasts until queued result and finished signals are both handled.
        return self.state.busy or self._network_stop_pending

    def stop_network_before_backend(self, action):
        try:
            self.controller.stop_model_network()
        except Exception as exc:
            self.view_state.set_model_error()
            self.ports.append_log(
                f"{action}推理前停止网络线程失败：{exc}",
                "error",
            )
            self._observe_runtime_state()
            return False
        return True

    def after_network_stop(self, action, continuation):
        if self.ports.stop_network_async is None:
            if self.stop_network_before_backend(action):
                return continuation()
            return False
        self._network_stop_pending = True
        self.ports.set_prediction_mode_controls_enabled(False)

        def stopped(error):
            self._network_stop_pending = False
            if self.state.close_pending:
                self.ports.begin_close_cleanup()
                return
            if error is not None:
                self.view_state.set_model_error()
                self.ports.append_log(str(error), "error")
                self.ports.set_prediction_mode_controls_enabled(True)
                self._observe_runtime_state()
                return
            continuation()

        try:
            self.ports.stop_network_async(stopped)
        except Exception as exc:
            stopped(exc)
        return True

    def select_weight_file(self):
        if self.busy or self.state.close_pending:
            return
        if self.controller.is_inference_running():
            self.ports.append_log(
                "请先停止推理服务，再选择其他模型",
                "warning",
            )
            return
        weights_path = self.ports.choose_weights_file()
        if not weights_path:
            return
        self.view_state.set_weight_file(weights_path)
        self.controller.set_weights_path(weights_path)

    def load_model(self):
        if self.state.close_pending:
            return
        if self.busy:
            self.ports.append_log("已有推理服务操作正在进行，请稍候", "warning")
            return
        if self.controller.weights_path is None:
            self.ports.append_log("请先选择模型文件", "warning")
            return

        runtime_name = self.controller.inference_runtime_display_name
        self.view_state.set_model_starting()
        prediction_mode = self.ports.settings.prediction_mode
        self.ports.append_log(
            f"正在启动 {runtime_name} 推理服务并加载"
            f"{MODE_DISPLAY_NAMES.get(prediction_mode, prediction_mode)}模型，"
            "首次加载可能需要几秒钟...",
            "info",
        )
        return self.after_network_stop("启动", lambda: self.start(INFERENCE_START, self.controller.load_model))

    def unload_model(self):
        if self.state.close_pending:
            return
        if self.busy:
            self.ports.append_log("已有推理服务操作正在进行，请稍候", "warning")
            return
        runtime_name = self.controller.inference_runtime_display_name
        self.view_state.set_model_stopping()
        self.ports.append_log(f"正在停止 {runtime_name} 推理服务...", "info")
        return self.after_network_stop("停止", lambda: self.start(INFERENCE_STOP, self.controller.unload_model))

    def restart_model(self):
        if self.state.close_pending:
            return
        if self.busy:
            self.ports.append_log("已有推理服务操作正在进行，请稍候", "warning")
            return
        if self.controller.weights_path is None:
            self.ports.append_log("请先选择模型文件", "warning")
            return
        runtime_name = self.controller.inference_runtime_display_name
        self.view_state.set_model_starting()
        self.ports.append_log(f"正在重启 {runtime_name} 推理服务...", "info")
        return self.after_network_stop("重启", lambda: self.start(INFERENCE_RESTART, self.controller.restart_model))

    def start(self, operation_name, operation, allow_when_closing=False):
        if self.state.close_pending and not allow_when_closing:
            return False
        if self.busy:
            self.ports.append_log("已有推理服务操作正在进行，请稍候", "warning")
            return False

        worker = self.worker_factory(operation_name, operation, self.ports.parent)
        worker.succeeded.connect(self.handle_success)
        worker.failed.connect(self.handle_failure)
        worker.cancelled.connect(self.handle_cancelled)
        worker.finished.connect(self.finish)
        if not self.state.attach(worker):
            worker.deleteLater()
            return False

        self.ports.set_prediction_mode_controls_enabled(False)
        try:
            worker.start()
        except Exception as exc:
            self.state.detach()
            worker.deleteLater()
            self.ports.set_prediction_mode_controls_enabled(True)
            self.handle_failure(operation_name, str(exc))
            return False
        return True

    def handle_success(self, operation_name):
        if self.state.close_pending or operation_name == INFERENCE_CLOSE:
            return

        runtime_name = self.controller.inference_runtime_display_name
        if operation_name == INFERENCE_STOP:
            self.view_state.set_model_stopped()
            self.predictions.clear()
            self.ports.append_log(f"{runtime_name} 推理服务已停止", "info")
        elif operation_name == INFERENCE_CLEANUP:
            self.view_state.set_model_stopped()
            self.predictions.clear()
            self.ports.append_log("失败操作残留的推理后端已清理", "info")
        elif operation_name in (INFERENCE_START, INFERENCE_RESTART):
            try:
                self.controller.start_model_network()
            except Exception as exc:
                self.handle_network_start_failure(operation_name, exc)
                return
            if self.controller.active_model_path:
                self.view_state.set_weight_file(self.controller.active_model_path)
            self.view_state.set_model_running()
            action = "启动" if operation_name == INFERENCE_START else "重启"
            self.ports.append_log(
                f"{runtime_name} 推理服务已{action}",
                "success",
            )
        self._observe_runtime_state()

    def handle_network_start_failure(self, operation_name, error):
        cleanup_details = ""
        try:
            self.controller.stop_model_network()
        except Exception as cleanup_error:
            cleanup_details = f"；网络线程清理失败：{cleanup_error}"

        self.state.request_cleanup()
        self.view_state.set_model_error()
        action = "启动" if operation_name == INFERENCE_START else "重启"
        self.ports.append_log(
            f"{action}推理网络失败：{error}{cleanup_details}；正在清理后端",
            "error",
        )
        self._observe_runtime_state()

    def handle_failure(self, operation_name, message):
        action = inference_operation_action(operation_name)
        self.ports.append_log(f"{action}失败：{message}", "error")

        if operation_name == INFERENCE_CLOSE:
            shutdown = self.ports.shutdown
            if shutdown is not None:
                shutdown.abort(message)
            else:
                self.state.abort_close()
            self.ports.set_window_enabled(True)
            self.ports.start_health_timer()
            self.view_state.set_model_error()
            self._observe_runtime_state()
            return
        if self.state.close_pending:
            return
        self.view_state.set_model_error()
        self._observe_runtime_state()

    def handle_cancelled(self, operation_name):
        if operation_name == INFERENCE_CLOSE:
            shutdown = self.ports.shutdown
            if shutdown is not None:
                shutdown.abort("关闭清理被取消")
            else:
                self.state.abort_close()
            self.ports.set_window_enabled(True)
            self.ports.start_health_timer()
            self.view_state.set_model_error()
            self.ports.append_log("关闭清理被取消，窗口保持打开", "warning")
            self._observe_runtime_state()
            return
        if self.state.close_pending:
            return
        self.view_state.set_model_error()
        self.ports.append_log(f"推理操作已取消：{operation_name}", "warning")
        self._observe_runtime_state()

    def finish(self):
        worker = self.state.detach()
        operation_name = None
        if worker is not None:
            operation_name = worker.operation_name
            worker.deleteLater()

        if self.state.close_pending:
            self.state.clear_cleanup()
            if operation_name == INFERENCE_CLOSE:
                self.ports.complete_close()
            else:
                self.defer(self.ports.begin_close_cleanup)
            return

        if self.state.take_cleanup():
            self.view_state.set_model_stopping()
            self.defer(self.start_backend_cleanup)
            return

        self.ports.set_prediction_mode_controls_enabled(True)

    def start_backend_cleanup(self):
        if self.state.close_pending:
            self.ports.begin_close_cleanup()
            return
        started = self.start(
            INFERENCE_CLEANUP,
            self.controller.unload_model,
        )
        if not started:
            self.ports.set_prediction_mode_controls_enabled(True)
            self.view_state.set_model_error()
            self.ports.append_log(
                "无法启动推理后端清理任务",
                "error",
            )

    def refresh_runtime_state(self):
        if self.state.close_pending or self.busy:
            return
        if self.controller.inference_state == STATE_RUNNING:
            self.controller.is_inference_running()
        state = self.controller.inference_state
        if not self.state.observe_runtime_state(state):
            return

        if state == STATE_RUNNING:
            self.view_state.set_model_running()
        elif state == STATE_STARTING:
            self.view_state.set_model_starting()
        elif state == STATE_STOPPING:
            self.view_state.set_model_stopping()
        elif state == STATE_ERROR:
            self.view_state.set_model_error()
            if self.controller.inference_last_error:
                self.ports.append_log(
                    f"推理服务异常：{self.controller.inference_last_error}",
                    "error",
                )
        else:
            self.view_state.set_model_stopped()

    def _observe_runtime_state(self):
        self.state.observe_runtime_state(self.controller.inference_state)


def _defer_to_qt_event_loop(callback):
    # Keep module import and unit testing independent from a concrete Qt
    # runtime; the real UI resolves QTimer only when deferred work is needed.
    from PyQt6.QtCore import QTimer

    QTimer.singleShot(0, callback)
