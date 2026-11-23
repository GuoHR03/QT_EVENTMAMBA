import queue
import logging
from typing import Optional

from PyQt6.QtCore import QObject, pyqtSignal

from backend.camera_service import CameraService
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
    playback_finished_signal = pyqtSignal()
    playback_progress_signal = pyqtSignal("qint64", "qint64")

    def __init__(self):
        super().__init__()
        self._network_result_signal.connect(self._handle_network_result)
        self.camera_queue = queue.Queue(maxsize=1)
        self.camera = CameraService(
            self.camera_queue,
            self.image_signal,
            self.camera_status_signal,
            self.playback_finished_signal,
            self.playback_progress_signal,
            source_ready_callback=self._handle_camera_source_ready,
        )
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

    @property
    def _pending_camera_network_thread(self):
        """Compatibility alias for callers migrating to the coordinator."""
        return self._session_coordinator.pending_network_thread

    @_pending_camera_network_thread.setter
    def _pending_camera_network_thread(self, value):
        self._session_coordinator.pending_network_thread = value

    def is_camera_running(self):
        return self.camera.is_running()

    @property
    def camera_state(self):
        return self.camera.state

    @property
    def camera_last_error(self):
        return self.camera.last_error

    def is_inference_running(self):
        running = self.inference.is_running()
        if not running:
            self.camera.set_analysis_enabled(False)
        return running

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
        network_thread = self._invalidate_network_for_camera_transition()
        restarted = self._run_camera_transition(
            network_thread,
            lambda: self.camera.set_input_file(
                file_path,
                config=config,
                restart_if_running=restart_if_running,
            ),
        )
        if not restarted:
            self._resume_network_thread(network_thread)
        return restarted

    def set_live_camera(self, config=None):
        network_thread = self._invalidate_network_for_camera_transition()
        restarted = self._run_camera_transition(
            network_thread,
            lambda: self.camera.set_live_camera(config=config),
        )
        if not restarted:
            self._resume_network_thread(network_thread)
        return restarted

    def start_camera(self, config):
        network_thread = self._invalidate_network_for_camera_transition()
        self._run_camera_transition(
            network_thread,
            lambda: self.camera.start(config=config),
        )

    def restart_camera(self, config=None):
        network_thread = self._invalidate_network_for_camera_transition()
        self._run_camera_transition(
            network_thread,
            lambda: self.camera.restart(config=config),
        )

    def seek_playback(self, seek_fraction):
        if not self.camera.is_running():
            return
        network_thread = self._invalidate_network_for_camera_transition()
        self._run_camera_transition(
            network_thread,
            lambda: self.camera.seek(seek_fraction),
        )

    def resume_playback_at(self, seek_fraction):
        """Resume a seek after the UI has completed its asynchronous stop."""
        if self.camera.thread is not None:
            raise RuntimeError("Previous camera thread must exit before resuming playback")
        network_thread = self._invalidate_network_for_camera_transition()
        self._run_camera_transition(network_thread, lambda: self.camera.seek(seek_fraction))

    def update_playback_config(self, config):
        network_thread = self._invalidate_network_for_camera_transition()
        restarted = self._run_camera_transition(
            network_thread,
            lambda: self.camera.apply_config(config),
        )
        if not restarted:
            # invalidate_generation() deliberately drops every pre-barrier
            # event and priority payload. Reinstall CONFIG before resuming so
            # an ROI/display hot update cannot let EVENTS overtake camera size.
            self._configure_network_for_camera(network_thread)
        LOGGER.info(
            "Playback config updated: palette=%s, fps=%s, speed=%sx, roi=%s, noise=%s/%sus",
            config.palette,
            config.fps,
            config.replay_factor,
            config.roi,
            config.noise_filter_type,
            config.noise_filter_threshold_us,
        )
        return restarted

    def stop_camera(self, preserve_error=False):
        network_thread = self._invalidate_network_for_camera_transition()
        try:
            if preserve_error:
                return self.camera.stop(emit_finished=False, preserve_error=True)
            return self.camera.stop(emit_finished=False)
        finally:
            self._resume_network_thread(network_thread)

    def stop_camera_async(self, completed, preserve_error=False):
        network_thread = self._invalidate_network_for_camera_transition()

        def stopped(error):
            try:
                self._resume_network_thread(network_thread)
            except Exception as exc:
                error = error or exc
            completed(error)

        try:
            self.camera.stop_async(stopped, preserve_error=preserve_error)
        except Exception:
            self._resume_network_thread(network_thread)
            raise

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
        # Model loading can take seconds.  Keep the camera's display path live,
        # but do not slice or normalize inference windows until the verified
        # network client is ready.
        self.camera.set_analysis_enabled(False)
        return self.inference.start_backend(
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
        # NetworkThread is a QObject and must be created by the UI thread.
        # Start it paused so CONFIG is always the first request for a source.
        self.camera.set_analysis_enabled(False)
        thread = self.inference.start_network(
            host=host,
            port=port,
            start_paused=True,
        )
        self._configure_network_for_camera(thread)
        return thread

    def stop_eventmamba_network(self):
        pending_thread = self._pending_camera_network_thread
        self.camera.set_analysis_enabled(False)
        network_thread = getattr(self.inference, "network_thread", None)
        invalidate = getattr(network_thread, "invalidate_generation", None)
        if callable(invalidate):
            try:
                invalidate()
            except Exception:
                # The hard stop below still prevents further emits.  Keep
                # shutdown progressing even if the optional queue barrier
                # could not be installed.
                LOGGER.exception("Failed to invalidate inference generation")
        try:
            result = self.inference.stop_network()
        except Exception:
            # stop_network() retains a still-live QThread on failure. Keep
            # this reference as well so the paused generation remains
            # recoverable and a later stop retry can target the same thread.
            self._pending_camera_network_thread = pending_thread
            raise
        self._pending_camera_network_thread = None
        return result

    def stop_eventmamba_network_async(self, completed):
        self.camera.set_analysis_enabled(False)
        thread = self.inference.network_thread
        if thread is not None:
            thread.invalidate_generation()

        def stopped(error):
            if error is None:
                self._pending_camera_network_thread = None
            completed(error)

        self.inference.stop_network_async(stopped)

    def stop_eventmamba_backend(self):
        self.camera.set_analysis_enabled(False)
        return self.inference.stop_backend()

    def restart_eventmamba_backend(
        self,
        port=DEFAULT_INFERENCE_PORT,
        host=DEFAULT_INFERENCE_HOST,
        *,
        weights_path=None,
    ):
        self.camera.set_analysis_enabled(False)
        return self.inference.restart_backend(
            self.prediction_mode,
            port=port,
            host=host,
            weights_path=weights_path,
        )

    def cancel_eventmamba_start(self):
        # The UI owns the operation worker and can request cancellation in the
        # narrow interval before that worker enters start_backend/restart_backend.
        return self.inference.cancel_start(force=True)

    def close(self):
        self.stop_camera()
        self.stop_eventmamba()

    def _enqueue_camera_config(self, width=None, height=None, network_thread=None):
        return self._session_coordinator.enqueue_camera_config(
            width,
            height,
            network_thread,
        )

    def _handle_network_result(self, result, timestamp, generation):
        """Forward only results belonging to the current UI-visible generation."""
        thread = getattr(self.inference, "network_thread", None)
        if thread is None:
            return
        is_current = getattr(thread, "is_generation_current", None)
        if is_current is None:
            return
        try:
            if not is_current(generation):
                return
        except RuntimeError:
            return
        self.prediction_signal.emit(result, int(timestamp))

    def _invalidate_network_for_camera_transition(self):
        return self._session_coordinator.invalidate_for_camera_transition()

    def _resume_network_thread(self, thread):
        return self._session_coordinator.resume_network_thread(thread)

    def _run_camera_transition(self, network_thread, operation):
        return self._session_coordinator.run_camera_transition(
            network_thread,
            operation,
        )

    def _handle_camera_source_ready(self, width, height):
        self._session_coordinator.handle_camera_source_ready(width, height)

    def _handle_camera_finished(self):
        # CameraService filters this signal by source generation. A delivered
        # finish therefore belongs to the current source, including an open
        # failure emitted just before its QThread returns.
        self._session_coordinator.handle_camera_finished()

    def _configure_network_for_camera(self, network_thread=None):
        return self._session_coordinator.configure_network_for_camera(
            network_thread,
        )
