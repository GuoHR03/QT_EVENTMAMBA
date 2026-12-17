"""Real Qt producer/UI boundary checks, isolated from global app exit flags."""

import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEventLoop, QObject, QThread, QTimer, pyqtSignal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.camera_service import CameraService


EPOCH = 1_650_973_019_494_464


class OutputSignals(QObject):
    image = pyqtSignal(object, "qint64")
    status = pyqtSignal(str)
    finished = pyqtSignal()
    progress = pyqtSignal("qint64", "qint64")


class BurstCamera(QThread):
    image_signal = pyqtSignal(object, "qint64")
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()
    progress_signal = pyqtSignal("qint64", "qint64")
    is_recording = False

    def __init__(self, epoch):
        super().__init__()
        self.epoch = epoch
        self.produced = threading.Event()

    def run(self):
        try:
            for index in range(1000):
                if self.isInterruptionRequested():
                    return
                image = np.full((2, 2, 3), index % 256, np.uint8)
                self.image_signal.emit(image, self.epoch + index)
            self.produced.set()
            while not self.isInterruptionRequested():
                self.msleep(1)
        finally:
            self.finished_signal.emit()

    def stop(self):
        self.requestInterruption()


def run_scenario(scenario):
    app = QCoreApplication([])
    outputs = OutputSignals()
    workers, received = [], []

    def factory(**kwargs):
        worker = BurstCamera(EPOCH if not workers else 10000)
        workers.append(worker)
        return worker

    metadata = SimpleNamespace(cancel_pending=lambda: None, duration_hint=lambda path: 0,
                               ensure_duration_scan=lambda *args, **kwargs: False)
    service = CameraService(queue.Queue(), outputs.image, outputs.status,
                            outputs.finished, outputs.progress,
                            thread_factory=factory, metadata_service=metadata)
    loop = QEventLoop()
    timed_out = [False]
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(lambda: (timed_out.__setitem__(0, True), loop.quit()))

    def draw(image, timestamp):
        assert QThread.currentThread() == app.thread()
        received.append((int(image[0, 0, 0]), timestamp))
        if scenario == "during_paint" and len(received) == 1:
            # Stall this paint while a producer submits another burst.
            def burst():
                for index in range(1000, 1100):
                    workers[0].image_signal.emit(
                        np.full((2, 2, 3), index % 256, np.uint8), EPOCH + index,
                    )
            producer = threading.Thread(target=burst)
            producer.start()
            producer.join(3)
            assert not producer.is_alive()
            assert len(received) == 1
        else:
            loop.quit()

    outputs.image.connect(draw)
    try:
        service.start()
        assert workers[0].produced.wait(3)
        assert received == []
        if scenario == "source_switch":
            old_handler = service._thread_image_handler
            service.set_input_file("second.raw", restart_if_running=True)
            assert workers[1].produced.wait(3)
            # A late old signal cannot overwrite the new source's snapshot.
            old_handler(np.zeros((2, 2, 3), np.uint8), EPOCH + 2000)
        timeout.start(3000)
        loop.exec()
        timeout.stop()
        assert not timed_out[0]
        if scenario == "burst":
            assert received == [(999 % 256, EPOCH + 999)]
        elif scenario == "during_paint":
            assert received == [(999 % 256, EPOCH + 999), (1099 % 256, EPOCH + 1099)]
        else:
            assert received == [(999 % 256, 10000 + 999)]
    finally:
        timeout.stop()
        service.stop(emit_finished=False)
        for worker in workers:
            if sip.isdeleted(worker):
                continue
            worker.stop()
            assert worker.wait(3000)


@pytest.mark.parametrize("scenario", ["burst", "during_paint", "source_switch"])
def test_real_qt_latest_frame_delivery(scenario):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), scenario],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    run_scenario(sys.argv[1])
