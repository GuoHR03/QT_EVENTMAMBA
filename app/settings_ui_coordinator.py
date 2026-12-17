"""Apply settings and restore controls without owning the main window."""

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Tuple

from backend.playback_config import PlaybackConfig, normalize_roi

from .controller_ports import CameraView, Roi, SettingsController
from .log_formatter import mode_display_name, noise_settings_message, roi_settings_message
from .prediction_state import PredictionState
from .settings import AppSettings
from .view_state import source_is_file


class SettingsEditor(Protocol):
    def set_roi_values(self, roi: Roi) -> None: ...

    def set_noise_filter_values(self, filter_type: str, threshold_us: int) -> None: ...

    def set_selected_mode(self, mode: str, emit_signal: bool = True) -> None: ...


class CaptureSettingsUi(Protocol):
    def sync_capture_settings(self) -> None: ...

    def refresh_camera_view_state(self) -> None: ...

    def restore_capture_controls(self, config: PlaybackConfig) -> None: ...


@dataclass(frozen=True)
class SettingsUiPorts:
    controller: SettingsController
    settings: AppSettings
    predictions: PredictionState
    view_state: CameraView
    editor: SettingsEditor
    capture: CaptureSettingsUi
    frame_size: Callable[[], Optional[Tuple[int, int]]]
    align_model_to_mode: Callable[[str], None]
    restart_inference: Callable[[], object]
    append_log: Callable[[str, str], None]
    set_runtime_status: Callable[[str, str, str], None]
    warn: Callable[[str, str], None]


class SettingsUiCoordinator:
    def __init__(self, ports: SettingsUiPorts):
        self.ports = ports

    def select_prediction_mode(self, mode: str) -> None:
        ports = self.ports
        ports.align_model_to_mode(mode)
        if not ports.controller.apply_prediction_mode(mode):
            return
        ports.predictions.clear()
        ports.set_runtime_status("mode", mode_display_name(mode), "info")
        ports.append_log(f"预测模式已切换为：{mode_display_name(mode)}", "info")
        if ports.controller.is_inference_running():
            ports.restart_inference()

    def _valid_roi(self, roi: Roi) -> bool:
        size = self.ports.frame_size()
        return roi is None or size is None or normalize_roi(roi, *size) is not None

    def requires_camera_restart(self, roi: Roi) -> bool:
        ports = self.ports
        return (roi != ports.settings.roi and self._valid_roi(roi)
                and ports.controller.is_camera_running() and not source_is_file(ports.controller))

    def apply(self, roi: Roi, mode: str, filter_type: str, threshold_us: int) -> None:
        ports = self.ports
        if not self._valid_roi(roi):
            ports.warn("区域无效", "ROI 与当前图像没有交集，请检查 X、Y、宽度和高度。")
            return

        mode_changed = mode != ports.settings.prediction_mode
        previous_roi = ports.settings.roi
        ports.capture.sync_capture_settings()
        camera_changed = ports.controller.apply_settings(roi, mode, filter_type, threshold_us)
        ports.align_model_to_mode(mode)
        if camera_changed:
            ports.capture.refresh_camera_view_state()

        ports.append_log(
            noise_settings_message(filter_type, ports.settings.noise_filter_threshold_us), "info",
        )
        applied_roi = ports.settings.roi
        if applied_roi != previous_roi:
            ports.predictions.clear()
        if applied_roi is not None or (roi is None and previous_roi is not None):
            ports.append_log(roi_settings_message(applied_roi, mode), "info")
        ports.set_runtime_status("mode", mode_display_name(mode), "info")
        if mode_changed and ports.controller.is_inference_running():
            ports.restart_inference()

    def recover_after_camera_failure(self, message: str) -> None:
        """Restore the applied state; do not retry or emit settings signals."""
        ports = self.ports
        ports.append_log(f"相机操作失败：{message}", "error")
        if source_is_file(ports.controller):
            ports.view_state.set_input_file(ports.controller.input_file_path or "")
        else:
            ports.view_state.set_live_camera()
        if ports.controller.is_camera_running():
            ports.capture.refresh_camera_view_state()
            ports.set_runtime_status("camera", "操作失败", "danger")
        else:
            ports.view_state.set_camera_error()

        ports.editor.set_roi_values(ports.settings.roi)
        ports.editor.set_noise_filter_values(
            ports.settings.noise_filter_type, ports.settings.noise_filter_threshold_us,
        )
        ports.editor.set_selected_mode(ports.settings.prediction_mode, emit_signal=False)
        ports.capture.restore_capture_controls(ports.settings.playback_config)
