from PyQt6.QtCore import QCoreApplication, QEventLoop, QThread, QTimer
import pytest
import subprocess
import sys
from pathlib import Path

from backend.qt_thread_join import AsyncThreadJoin


def run_scenario(timeout_ms, expected):
    app = QCoreApplication.instance() or QCoreApplication([])
    class Worker(QThread):
        def run(self):
            self.msleep(80)
    worker = Worker()
    loop = QEventLoop()
    results, beats = [], []
    pulse = QTimer()
    pulse.setInterval(1)
    pulse.timeout.connect(lambda: beats.append(True))
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    def completed(joined):
        assert QThread.currentThread() == app.thread()
        results.append(joined)
        loop.quit()
    worker.start()
    join = AsyncThreadJoin(worker, timeout_ms, completed)
    assert results == []
    pulse.start()
    deadline.start(2000)
    try:
        loop.exec()
        assert results == [expected]
        assert beats
    finally:
        pulse.stop()
        deadline.stop()
        assert worker.wait(2000)
    # A late finished signal after a timeout must not complete a second time.
    app.processEvents()
    assert results == [expected]


@pytest.mark.parametrize("timeout_ms, expected", [(1000, True), (5, False)])
def test_async_join_keeps_event_loop_live_and_reports_once(timeout_ms, expected):
    # Other lifecycle tests intentionally quit the global Qt application.
    result = subprocess.run([sys.executable, '-c',
        'import runpy; ns=runpy.run_path(' + repr(str(Path(__file__).resolve())) +
        '); ns["run_scenario"](' + repr(timeout_ms) + ', ' + repr(expected) + ')'],
        capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
