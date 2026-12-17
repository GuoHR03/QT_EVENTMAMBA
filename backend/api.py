import logging
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

from backend.camera_service import CameraService
from backend.event_processing import LatestQueue
from backend.inference_service import InferenceService
from backend.inference_session_coordinator import InferenceSessionCoordinator
from backend.model_contract import MODE_CENTER
from backend.playback_config import PlaybackConfig
from backend.settings import DEFAULT_INFERENCE_HOST, DEFAULT_INFERENCE_PORT

LOGGER = logging.getLogger(__name__)


class BackendAPI(QObject):
    image_signal = pyqtSignal(object, "qint64")
    camera_status_signal = pyqtSignal(str)
    prediction_signal = pyqtSignal(object, "qint64")
    _network_result_signal = pyqtSignal(object, "qint64", object)
    _duration_result_signal = pyqtSignal(str, "qint64", object)
    playback_finished_signal = pyqtSignal()
    playback_progress_signal = pyqtSignal("qint64", "qint64")

    def __init__(self):
        super().__init__()
        self._network_result_signal.connect(self._handle_network_result)
        self.camera_queue = LatestQueue(maxsize=1)
        self.camera = CameraService(
            self.camera_queue,
            self.image_signal,
            self.camera_status_signal,
            self.playback_finished_signal,
            self.playback_progress_signal,
            source_ready_callback=self._handle_camera_source_ready,
            metadata_result_callback=self._duration_result_signal.emit,
        )
        self._duration_result_signal.connect(self._handle_duration_result)
        self.inference = InferenceService(
            self.camera_queue,
            prediction_callback=self._network_result_signal.emit,
        )
        self.prediction_mode = MODE_CENTER
        self._session_coordinator = InferenceSessionCoordinator(
            camera_getter=lambda: self.camera,
            inference_getter=lambda: self.inference,
            payload_queue_getter=lambda: self.camera_queue,
            prediction_mode_getter=lambda: self.prediction_mode,
        )
        self.playback_finished_signal.connect(self._handle_camera_finished)

    def is_camera_running(self):
        return self.camera.is_running()

    @property
    def camera_state(self):
        return self.camera.state

    @property
    def camera_last_error(self):
        return self.camera.last_error

    def is_inference_running(self):
        return self._session_coordinator.is_inference_running()

    def is_recording(self):
        return self.camera.is_recording()

    @property
    def source_mode(self):
        return self.camera.source_mode

    @property
    def input_file_path(self) -> Optional[str]:
        return self.camera.file_path

    def current_playback_config(self) -> PlaybackConfig:
        """Return the applied configuration, including after a failed transition."""
        return self.camera.current_config()

    @property
    def inference_state(self) -> str:
        return self.inference.state

    @property
    def inference_last_error(self) -> Optional[str]:
        return self.inference.last_error

    @property
    def inference_runtime_kind(self) -> str:
        return self.inference.runtime_kind

    @property
    def inference_runtime_display_name(self) -> str:
        return self.inference.runtime_display_name

    @property
    def active_model_path(self) -> Optional[str]:
        return self.inference.active_model_path

    def set_input_file(self, file_path, config=None, restart_if_running=False):
        return self._session_coordinator.run_camera_transition(
            lambda: self.camera.set_input_file(
                file_path, config=config, restart_if_running=restart_if_running,
            ),
            on_no_restart=self._session_coordinator.resume_network_thread,
        )

    def set_live_camera(self, config=None):
        return self._session_coordinator.run_camera_transition(
            lambda: self.camera.set_live_camera(config=config),
            on_no_restart=self._session_coordinator.resume_network_thread,
        )

    def start_camera(self, config):
        self._session_coordinator.run_camera_transition(lambda: self.camera.start(config=config))

    def restart_camera(self, config=None):
        self._session_coordinator.run_camera_transition(lambda: self.camera.restart(config=config))

    def seek_playback(self, seek_fraction):
        if self.camera.is_running():
            self._session_coordinator.run_camera_transition(lambda: self.camera.seek(seek_fraction))

    def resume_playback_at(self, seek_fraction):
        """Resume a seek after the UI has completed its asynchronous stop."""
        self.camera.require_stopped()
        self._session_coordinator.run_camera_transition(lambda: self.camera.seek(seek_fraction))

    def update_playback_config(self, config):
        return self._session_coordinator.update_playback_config(config)

    def stop_camera(self, preserve_error=False):
        return self._session_coordinator.stop_camera(preserve_error)

    def stop_camera_async(self, completed, preserve_error=False):
        self._session_coordinator.stop_camera_async(completed, preserve_error)

    def set_prediction_mode(self, mode):
        mode_changed = self.prediction_mode != mode
        self.prediction_mode = mode
        LOGGER.info("Prediction mode set to: %s", mode)
        return bool(
            mode_changed
            and self.is_inference_running()
            and self.inference.weights_path
        )

    def start_recording(self):
        return self.camera.start_recording()

    def stop_recording(self):
        return self.camera.stop_recording()

    def stop_eventmamba(self):
        errors = []
        try:
            self.stop_eventmamba_network()
        except Exception as exc:
            errors.append(exc)
        try:
            self.stop_eventmamba_backend()
        except Exception as exc:
            errors.append(exc)
        if errors:
            message = "; ".join(str(error) for error in errors)
            raise RuntimeError(f"Failed to stop inference service: {message}")
        return True

    def start_eventmamba_backend(
        self,
        weights_path,
        port=DEFAULT_INFERENCE_PORT,
        host=DEFAULT_INFERENCE_HOST,
    ):
        return self._session_coordinator.change_backend(
            self.inference.start_backend,
            weights_path,
            self.prediction_mode,
            port=port,
            host=host,
        )

    def start_eventmamba_network(
        self,
        port=DEFAULT_INFERENCE_PORT,
        host=DEFAULT_INFERENCE_HOST,
    ):
        return self._session_coordinator.start_network(host, port)

    def stop_eventmamba_network(self):
        return self._session_coordinator.stop_network()

    def stop_eventmamba_network_async(self, completed):
        self._session_coordinator.stop_network_async(completed)

    def stop_eventmamba_backend(self):
        return self._session_coordinator.change_backend(self.inference.stop_backend)

    def restart_eventmamba_backend(
        self,
        port=DEFAULT_INFERENCE_PORT,
        host=DEFAULT_INFERENCE_HOST,
        *,
        weights_path=None,
    ):
        return self._session_coordinator.change_backend(
            self.inference.restart_backend,
            self.prediction_mode,
            port=port,
            host=host,
            weights_path=weights_path,
        )

    def cancel_eventmamba_start(self):
        # The UI owns the operation worker and can request cancellation in the
        # narrow interval before that worker enters start_backend/restart_backend.
        return self.inference.cancel_start(force=True)

    def close_metadata_resources(self):
        self.camera.close_metadata_resources()

    def _handle_duration_result(self, path, duration, generation):
        self.camera.apply_resolved_duration(path, duration, generation)

    def close(self):
        self.close_metadata_resources()
        self.stop_camera()
        self.stop_eventmamba()

    def _handle_network_result(self, result, timestamp, generation):
        """Forward only results belonging to the current UI-visible generation."""
        if not self._session_coordinator.accepts_result(generation):
            return
        self.prediction_signal.emit(result, int(timestamp))

    def _handle_camera_source_ready(self, width, height):
        self._session_coordinator.handle_camera_source_ready(width, height)

    def _handle_camera_finished(self):
        # CameraService filters this signal by source generation. A delivered
        # finish therefore belongs to the current source, including an open
        # failure emitted just before its QThread returns.
        self._session_coordinator.handle_camera_finished()
