import pytest
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from PyQt6.QtCore import QCoreApplication, QEventLoop, QThread, QTimer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.qt_thread_wait import wait_for_thread, ui_thread_wait_in_progress


class SlowThread(QThread):
    def run(self):
        self.msleep(150)


def check_ui_timers_continue_while_thread_is_joined():
    worker = SlowThread()
    ticks = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(ui_thread_wait_in_progress()))
    worker.start()
    timer.start()
    try:
        assert wait_for_thread(worker, 1000)
        assert len(ticks) >= 2
        assert all(ticks)
        assert not ui_thread_wait_in_progress()
    finally:
        timer.stop()
        worker.wait(1000)


def check_wait_does_not_poll_a_running_worker():
    class Worker(SlowThread):
        probes = 0

        def wait(self, timeout_ms):
            if self.isRunning():
                self.probes += 1
            return super().wait(timeout_ms)

    worker = Worker()
    worker.start()
    try:
        assert wait_for_thread(worker, 1000)
        # One fast path and one check after connecting the finished signal.
        assert worker.probes <= 2
    finally:
        worker.wait(1000)


def check_timeout_retains_live_thread_and_clears_wait_guard():
    worker = SlowThread()
    worker.start()
    try:
        assert not wait_for_thread(worker, 10)
        assert worker.isRunning()
        assert not ui_thread_wait_in_progress()
        assert wait_for_thread(worker, 1000)
    finally:
        worker.wait(1000)


def check_camera_action_blocks_reentry_and_defers_close_until_join_finishes():
    from app.widget import MainWindow
    from app.camera_ui_coordinator import CameraUiCoordinator

    class Window:
        _deferred_close_requested = False
        enabled = True
        close_count = 0
        shutdown = SimpleNamespace(pending=False)

        def isEnabled(self):
            return self.enabled

        def setEnabled(self, enabled):
            self.enabled = enabled

        def close(self):
            assert not ui_thread_wait_in_progress()
            self.close_count += 1

        def _retry_deferred_close(self):
            MainWindow._retry_deferred_close(self)

    window, worker = Window(), SlowThread()
    window.camera_ui = CameraUiCoordinator(SimpleNamespace(
        shutdown_pending=lambda: window.shutdown.pending,
        window_enabled=window.isEnabled,
        set_window_enabled=window.setEnabled,
    ))
    attempts = []
    event = SimpleNamespace(ignore=lambda: attempts.append("close deferred"))

    def while_waiting():
        assert not window.enabled
        window.camera_ui.run_action(lambda: attempts.append("reentered"))
        MainWindow.closeEvent(window, event)

    worker.start()
    QTimer.singleShot(20, while_waiting)
    try:
        assert window.camera_ui.run_action(lambda: wait_for_thread(worker, 1000))
        assert window.enabled
        assert attempts == ["close deferred"]
        loop = QEventLoop()
        QTimer.singleShot(60, loop.quit)
        loop.exec()
        assert window.close_count == 1
    finally:
        worker.wait(1000)


@pytest.mark.parametrize("scenario", [
    "ui_timers_continue_while_thread_is_joined",
    "wait_does_not_poll_a_running_worker",
    "timeout_retains_live_thread_and_clears_wait_guard",
    "camera_action_blocks_reentry_and_defers_close_until_join_finishes",
])
def test_qt_wait_in_fresh_application(scenario):
    # Other tests intentionally call QCoreApplication.quit(). A separate
    # process avoids inheriting the application-wide exit flag and timers.
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), scenario],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    app = QCoreApplication([])
    globals()["check_" + sys.argv[1]]()
