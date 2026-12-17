class AppController:
    def __init__(self, settings, backend=None):
        self.settings = settings
        if backend is None:
            from backend.api import BackendAPI

            backend = BackendAPI()
        self.backend = backend
        self.input_file_path = None
        self.weights_path = None
        # BackendAPI starts in center mode, while the UI may restore ellipse
        # mode from persisted preferences.  Synchronize the backend before a
        # model can be loaded so the visible selection and the launched model
        # cannot disagree on the first inference session.
        initial_mode = str(
            getattr(self.settings, "prediction_mode", "center") or "center"
        ).strip().lower()
        self.backend.set_prediction_mode(initial_mode)

    def is_camera_running(self):
        return self.backend.is_camera_running()

    @property
    def camera_state(self):
        return self.backend.camera_state

    @property
    def camera_last_error(self):
        return self.backend.camera_last_error

    def is_recording(self):
        return self.backend.is_recording()

    def is_inference_running(self):
        return self.backend.is_inference_running()

    @property
    def inference_state(self):
        return self.backend.inference_state

    @property
    def inference_last_error(self):
        return self.backend.inference_last_error

    @property
    def source_mode(self):
        return self.backend.source_mode

    @property
    def inference_runtime_kind(self):
        return self.backend.inference_runtime_kind

    @property
    def inference_runtime_display_name(self):
        return self.backend.inference_runtime_display_name

    @property
    def active_model_path(self):
        return self.backend.active_model_path

    def connect_view(self, image_handler, status_handler, prediction_handler, playback_finished_handler, progress_handler=None):
        self.backend.image_signal.connect(image_handler)
        self.backend.camera_status_signal.connect(status_handler)
        self.backend.prediction_signal.connect(prediction_handler)
        self.backend.playback_finished_signal.connect(playback_finished_handler)
        if progress_handler is not None:
            self.backend.playback_progress_signal.connect(progress_handler)

    def sync_capture_settings(self, palette, fps, replay_factor=1.0):
        self.settings.update_capture(palette, fps, replay_factor)

    def start_camera(self):
        self.backend.start_camera(self.settings.playback_config)

    def update_replay_factor(self):
        self._commit_playback_config(self.settings.playback_config)

    def update_display_settings(self):
        self._commit_playback_config(self.settings.playback_config)

    def stop_camera(self, preserve_error=False):
        if preserve_error:
            self.backend.stop_camera(preserve_error=True)
        else:
            self.backend.stop_camera()

    def seek_playback(self, seek_fraction):
        self.backend.seek_playback(seek_fraction)

    def resume_playback_at(self, seek_fraction):
        self.backend.resume_playback_at(seek_fraction)

    def stop_camera_async(self, completed, preserve_error=False):
        self.backend.stop_camera_async(completed, preserve_error=preserve_error)

    def start_recording(self):
        return self.backend.start_recording()

    def stop_recording(self):
        return self.backend.stop_recording()

    def toggle_recording(self):
        if not self.is_camera_running():
            return None
        if self.is_recording():
            return False if self.stop_recording() else None
        return bool(self.start_recording())

    def set_input_file(self, file_path, restart_if_running=False):
        if not file_path:
            return self.set_live_camera()

        selected = str(file_path)
        try:
            restarted = self.backend.set_input_file(
                selected, config=self.settings.playback_config,
                restart_if_running=restart_if_running,
            )
        except Exception:
            self._sync_source_after_failure()
            raise
        self.input_file_path = selected
        return restarted

    def set_live_camera(self):
        try:
            restarted = self.backend.set_live_camera(config=self.settings.playback_config)
        except Exception:
            self._sync_source_after_failure()
            raise
        self.input_file_path = None
        return restarted

    def _sync_source_after_failure(self):
        self.input_file_path = self.backend.input_file_path
        self._restore_applied_playback_config()

    def _restore_applied_playback_config(self):
        actual = self.backend.current_playback_config()
        self.settings.playback_config = actual

    def set_weights_path(self, weights_path):
        self.weights_path = weights_path
        return self.weights_path

    def load_model(self):
        """Start only the blocking inference backend phase.

        NetworkThread is a Qt object, so the view starts it separately on the
        UI thread after this worker operation succeeds.
        """
        if not self.weights_path:
            raise ValueError("weights_path is required")
        return self.backend.start_eventmamba_backend(self.weights_path)

    def start_model_network(self):
        """Create NetworkThread on the caller's (UI) thread."""
        return self.backend.start_eventmamba_network()

    def stop_model_network(self):
        """Destroy NetworkThread on the caller's (UI) thread."""
        return self.backend.stop_eventmamba_network()

    def stop_model_network_async(self, completed):
        self.backend.stop_eventmamba_network_async(completed)

    def unload_model(self):
        """Stop only the blocking inference backend phase."""
        return self.backend.stop_eventmamba_backend()

    def restart_model(self):
        if not self.weights_path:
            raise ValueError("weights_path is required")
        return self.backend.restart_eventmamba_backend(weights_path=self.weights_path)

    def cancel_model_start(self):
        return self.backend.cancel_eventmamba_start()

    def apply_settings(self, roi, mode, filter_type, threshold_us):
        previous = self.settings.playback_config

        current = previous.with_updates(
            roi=roi, noise_filter_type=filter_type,
            noise_filter_threshold_us=threshold_us,
        )
        changed = current != previous
        # An identical request can retry a filter that failed during startup.
        self._commit_playback_config(current)
        self.apply_prediction_mode(mode)
        return changed

    def _commit_playback_config(self, config):
        try:
            self.backend.update_playback_config(config)
        except Exception:
            self._restore_applied_playback_config()
            raise
        self.settings.playback_config = config

    def apply_prediction_mode(self, mode):
        mode = str(mode or "").strip().lower()
        changed = mode != self.settings.prediction_mode
        self.settings.update_prediction(mode)
        self.backend.set_prediction_mode(mode)
        return changed

    def close_ui_resources(self):
        """Release Qt-owned resources; call this from the UI thread."""
        errors = []
        try:
            self.stop_camera()
        except Exception as exc:
            errors.append(exc)
        try:
            self.stop_model_network()
        except Exception as exc:
            errors.append(exc)
        if errors:
            raise RuntimeError("; ".join(str(error) for error in errors))
        return True

    def close_backend_resources(self):
        """Release the blocking backend process; call this from a worker."""
        result = self.unload_model()
        self.backend.close_metadata_resources()
        return result
