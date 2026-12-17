"""Coordinate camera transitions with the inference request generation."""

import logging
import queue

from backend.lifecycle import STATE_RUNNING
from backend.model_contract import is_supported_model_mode


LOGGER = logging.getLogger(__name__)


class InferenceSessionCoordinator:
    """Own the ordering contract between camera state and inference traffic.

    Dependencies are supplied through getters because the application replaces
    services in tests and may replace them during future runtime reconfiguration.
    Keeping this object free of Qt types also makes the synchronization policy
    independently testable.
    """

    def __init__(
        self,
        camera_getter,
        inference_getter,
        payload_queue_getter,
        prediction_mode_getter,
    ):
        self._camera_getter = camera_getter
        self._inference_getter = inference_getter
        self._payload_queue_getter = payload_queue_getter
        self._prediction_mode_getter = prediction_mode_getter
        self.pending_network_thread = None

    @property
    def camera(self):
        return self._camera_getter()

    @property
    def inference(self):
        return self._inference_getter()

    @property
    def prediction_mode(self):
        return self._prediction_mode_getter()

    def is_inference_running(self):
        running = self.inference.is_running()
        if not running:
            self.camera.set_analysis_enabled(False)
        return running

    def accepts_result(self, generation):
        thread = self.inference.network_thread
        return thread is not None and thread.is_generation_current(generation)

    def change_backend(self, operation, *args, **kwargs):
        # Keep preview live while the model loads. Only CONFIG + resume
        # on a usable connection can re-enable event window generation.
        self.camera.set_analysis_enabled(False)
        return operation(*args, **kwargs)

    def start_network(self, host, port):
        self.camera.set_analysis_enabled(False)
        thread = self.inference.start_network(host=host, port=port, start_paused=True)
        self.configure_network_for_camera(thread)
        return thread

    def _prepare_network_stop(self, *, best_effort=False):
        self.camera.set_analysis_enabled(False)
        thread = self.inference.network_thread
        if thread is not None:
            try:
                thread.invalidate_generation()
            except Exception:
                if not best_effort:
                    raise
                LOGGER.exception("Failed to invalidate inference generation")

    def stop_network(self):
        # Synchronous cleanup must still attempt to stop an invalid Qt handle.
        self._prepare_network_stop(best_effort=True)
        result = self.inference.stop_network()
        # A failed stop must retain the pending handle for a retry.
        self.pending_network_thread = None
        return result

    def stop_network_async(self, completed):
        self._prepare_network_stop()

        def stopped(error):
            if error is None:
                self.pending_network_thread = None
            completed(error)

        self.inference.stop_network_async(stopped)

    def stop_camera(self, preserve_error=False):
        network_thread = self.invalidate_for_camera_transition()
        try:
            if preserve_error:
                return self.camera.stop(emit_finished=False, preserve_error=True)
            return self.camera.stop(emit_finished=False)
        finally:
            self.resume_network_thread(network_thread)

    def stop_camera_async(self, completed, preserve_error=False):
        network_thread = self.invalidate_for_camera_transition()

        def stopped(error):
            try:
                self.resume_network_thread(network_thread)
            except Exception as exc:
                error = error or exc
            completed(error)

        try:
            self.camera.stop_async(stopped, preserve_error=preserve_error)
        except Exception:
            self.resume_network_thread(network_thread)
            raise

    def update_playback_config(self, config):
        previous = self.camera.current_config()
        retry = self.camera.filter_retry_pending
        if previous == config and not retry:
            return False

        # Only these fields can change without invalidating inference data.
        display_only = previous.with_updates(
            palette=config.palette, fps=config.fps, replay_factor=config.replay_factor,
        ) == config
        if display_only and not retry:
            restarted = self.camera.apply_config(config)
        else:
            restarted = self.run_camera_transition(
                lambda: self.camera.apply_config(config),
                on_no_restart=self.configure_network_for_camera,
            )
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

    def enqueue_camera_config(self, width=None, height=None, network_thread=None):
        if not self.camera.is_running():
            return False
        if not is_supported_model_mode(self.prediction_mode):
            return False
        if width is None or height is None:
            camera_size = self.camera.current_size()
            if camera_size is None:
                return False
            width, height = camera_size
        payload = {
            "msg_type": "CONFIG",
            "width": int(width),
            "height": int(height),
            "prediction_mode": self.prediction_mode,
        }
        if network_thread is not None:
            network_thread.replace_pending_payload(payload)
            return True
        return self.replace_queue_payload(payload)

    def replace_queue_payload(self, payload):
        payload_queue = self._payload_queue_getter()
        for _attempt in range(100):
            try:
                payload_queue.put_nowait(payload)
                return True
            except queue.Full:
                try:
                    payload_queue.get_nowait()
                except queue.Empty:
                    continue
        LOGGER.error("Could not replace pending camera payload with CONFIG")
        return False

    def active_network_thread(self):
        thread = self.inference.network_thread
        return thread if self.network_thread_is_usable(thread) else None

    def network_thread_is_usable(self, thread):
        current_thread = self.inference.network_thread
        if thread is None or thread is not current_thread:
            return False
        if self.inference.state != STATE_RUNNING:
            return False
        try:
            # InferenceService checks QThread.isRunning() and process liveness.
            return bool(self.inference.is_running())
        except RuntimeError:
            # Qt may have destroyed the underlying C++ object.
            return False

    def invalidate_for_camera_transition(self):
        self.camera.set_analysis_enabled(False)
        thread = self.active_network_thread()
        if thread is None:
            return None
        thread.invalidate_generation()
        self.pending_network_thread = thread
        return thread

    def resume_network_thread(self, thread):
        if not self.network_thread_is_usable(thread):
            return False
        thread.resume_generation()
        self.camera.set_analysis_enabled(True)
        if self.pending_network_thread is thread:
            self.pending_network_thread = None
        return True

    def run_camera_transition(self, operation, *, on_no_restart=None):
        """A restarted source resumes through source_ready, never before CONFIG."""
        thread = self.invalidate_for_camera_transition()
        try:
            result = operation()
        except Exception:
            self.resume_network_thread(thread)
            raise
        if on_no_restart is not None and not result:
            on_no_restart(thread)
        return result

    def handle_camera_source_ready(self, width, height):
        network_thread = self.pending_network_thread
        if network_thread is None:
            network_thread = self.active_network_thread()
        if network_thread is None:
            return False
        if self.enqueue_camera_config(width, height, network_thread=network_thread):
            return self.resume_network_thread(network_thread)
        return False

    def handle_camera_finished(self):
        return self.resume_network_thread(self.pending_network_thread)

    def configure_network_for_camera(self, network_thread=None):
        if network_thread is None:
            network_thread = self.invalidate_for_camera_transition()
        else:
            self.pending_network_thread = network_thread
        if network_thread is None:
            return False
        if not self.camera.is_running():
            self.resume_network_thread(network_thread)
            return False
        camera_size = self.camera.current_size()
        if camera_size is None:
            return False
        configured = self.enqueue_camera_config(
            *camera_size,
            network_thread=network_thread,
        )
        if configured or not is_supported_model_mode(self.prediction_mode):
            self.resume_network_thread(network_thread)
        return configured
