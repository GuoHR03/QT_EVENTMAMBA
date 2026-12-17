from backend.api import BackendAPI
from backend.Camera import CameraThread


INI30_TIMESTAMP = 1_650_973_019_494_464


def test_progress_coalesces_updates_but_delivers_first_and_final(monkeypatch):
    from types import SimpleNamespace

    clock = [1.0]
    monkeypatch.setattr("backend.Camera.time", SimpleNamespace(monotonic=lambda: clock[0]))
    thread = CameraThread()
    received = []
    thread.progress_signal.connect(lambda current, total: received.append(current))

    def replay():
        for stamp in (0, 10000, 20000, 30000):
            thread._publish_progress(stamp, 100000)
        clock[0] += 0.07
        thread._publish_progress(70000, 100000)
        thread._publish_progress(99999, 100000)

    monkeypatch.setattr(thread.coordinator, "run", replay)
    thread.run()
    assert received == [0, 70000, 99999]


def test_camera_thread_preserves_ini30_timestamp():
    received = []
    thread = CameraThread()
    thread.image_signal.connect(lambda _image, timestamp: received.append(timestamp))

    thread.image_signal.emit(None, INI30_TIMESTAMP)

    assert received == [INI30_TIMESTAMP]


def test_backend_api_preserves_frame_and_prediction_timestamps():
    api = BackendAPI()
    frames = []
    predictions = []
    api.image_signal.connect(lambda _image, timestamp: frames.append(timestamp))
    api.prediction_signal.connect(lambda _result, timestamp: predictions.append(timestamp))

    api.image_signal.emit(None, INI30_TIMESTAMP)
    api.prediction_signal.emit(None, INI30_TIMESTAMP)

    assert frames == [INI30_TIMESTAMP]
    assert predictions == [INI30_TIMESTAMP]


def test_metadata_results_are_delivered_on_qt_owner_thread():
    import subprocess
    import sys
    code = '''
import threading
from PyQt6.QtCore import QCoreApplication, QEventLoop, QTimer
from backend.api import BackendAPI
app = QCoreApplication([])
api = BackendAPI()
api.camera.file_path = "events.raw"
api.camera._source_generation = 7
main_thread = threading.get_ident()
seen = []
original = api.camera.apply_resolved_duration
def handle(*args):
    seen.append(threading.get_ident())
    original(*args)
api.camera.apply_resolved_duration = handle
worker = threading.Thread(target=lambda: api.camera._metadata_result_callback("events.raw", 5000000000, 7))
worker.start()
worker.join()
assert seen == []
loop = QEventLoop()
api.playback_progress_signal.connect(lambda *_: loop.quit())
QTimer.singleShot(2000, loop.quit)
loop.exec()
assert seen == [main_thread]
assert api.camera._last_progress_total_us == 5000000000
api.close()
'''
    subprocess.run([sys.executable, "-c", code], check=True, timeout=10)
