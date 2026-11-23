import logging

from PyQt6.QtCore import QThread, pyqtSignal

from backend.playback_coordinator import PlaybackCoordinator


class CameraThread(QThread):
    """Qt thread and signal adapter for PlaybackCoordinator."""

    cooperative_stop_timeout_ms = 3000

    # AEDAT4 recordings can carry epoch-based microsecond timestamps, which
    # exceed Qt's 32-bit ``int`` range (INI30 is around 1.65e15).
    image_signal = pyqtSignal(object, "qint64")
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()
    error_signal = pyqtSignal(str)
    progress_signal = pyqtSignal("qint64", "qint64")
    source_ready_signal = pyqtSignal(int, int)

    def __init__(
        self,
        config_controller=None,
        target_queue=None,
        file_path="",
        seek_fraction=0.0,
        duration_hint_us=0,
        report_noise_filter_status=True,
        analysis_enabled=False,
    ):
        super().__init__()
        self.coordinator = PlaybackCoordinator(
            config_controller=config_controller,
            target_queue=target_queue,
            input_path=file_path,
            seek_fraction=seek_fraction,
            duration_hint_us=duration_hint_us,
            report_noise_filter_status=report_noise_filter_status,
            analysis_enabled=analysis_enabled,
            frame_callback=self.image_signal.emit,
            status_callback=self.status_signal.emit,
            progress_callback=self.progress_signal.emit,
            source_ready_callback=self.source_ready_signal.emit,
        )

    def run(self):
        try:
            self.coordinator.run()
        except Exception as exc:
            logging.getLogger(__name__).exception("Camera playback failed")
            self.error_signal.emit(str(exc) or type(exc).__name__)
        finally:
            self.finished_signal.emit()

    def stop(self):
        self.coordinator.stop()

    def update_config(self, config):
        return self.coordinator.update_config(config)

    def set_analysis_enabled(self, enabled):
        return self.coordinator.set_analysis_enabled(enabled)

    def start_recording(self):
        return self.coordinator.start_recording()

    def stop_recording(self):
        return self.coordinator.stop_recording()

    @property
    def is_recording(self):
        return self.coordinator.is_recording

    @property
    def width(self):
        return self.coordinator.width

    @property
    def height(self):
        return self.coordinator.height
