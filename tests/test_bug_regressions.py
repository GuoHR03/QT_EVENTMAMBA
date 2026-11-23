"""Regression coverage for the October project bug review."""

import math
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from app.controller import AppController
from app.prediction_overlay import PredictionSample, select_prediction_for_frame
from app.settings import AppSettings
from backend.ellipse_geometry import transform_ellipse_axes
from backend.inference_backend_runtime import build_windows_launch
from backend.recording import RawRecorder
from backend.renderer_factory import MetavisionFrameRenderer
from backend.source_factory import create_h5_source
from tools import predict_aedat_ellipse as offline


@pytest.mark.parametrize("action", ["file", "live"])
@pytest.mark.parametrize("committed", [False, True])
def test_controller_source_tracks_backend_after_failed_switch(action, committed):
    camera = SimpleNamespace(file_path="old.h5")

    def fail(*args, **kwargs):
        if committed:
            camera.file_path = "new.h5" if action == "file" else ""
            backend.input_file_path = camera.file_path
        raise RuntimeError("source switch failed")

    config = AppSettings().playback_config
    backend = SimpleNamespace(input_file_path=camera.file_path,
                              current_playback_config=lambda: config,
                              set_prediction_mode=lambda mode: None,
                              set_input_file=fail, set_live_camera=fail)
    controller = AppController(AppSettings(), backend)
    controller.input_file_path = "old.h5"
    with pytest.raises(RuntimeError, match="source switch failed"):
        if action == "file":
            controller.set_input_file("new.h5", restart_if_running=True)
        else:
            controller.set_live_camera()
    assert controller.input_file_path == camera.file_path


@pytest.mark.parametrize("action", ["settings", "display", "speed"])
def test_failed_settings_update_can_be_retried(action):
    calls = []

    def apply(config):
        calls.append(config)
        if len(calls) == 1:
            raise RuntimeError("temporary renderer error")

    backend = SimpleNamespace(set_prediction_mode=lambda mode: None,
                              current_playback_config=lambda: previous,
                              update_playback_config=apply)
    settings = AppSettings()
    controller = AppController(settings, backend)
    previous = settings.playback_config

    def attempt():
        if action == "settings":
            return controller.apply_settings((10, 20, 30, 40), "ellipse", "trail", 20000)
        controller.sync_capture_settings("Light", 60, 2.0)
        return controller.update_display_settings() if action == "display" else controller.update_replay_factor()

    with pytest.raises(RuntimeError, match="temporary renderer error"):
        attempt()
    assert settings.playback_config == previous
    assert settings.prediction_mode == "center"
    attempt()
    assert len(calls) == 2
    assert settings.playback_config == calls[-1] != previous


def test_renderer_keeps_old_settings_on_failure_and_retries():
    created = []

    def factory(*args):
        created.append(args)
        if len(created) == 2:
            raise RuntimeError("allocation failed")
        return object()

    renderer = MetavisionFrameRenderer(320, 240, 30, "Dark", None, factory)
    original = renderer._generator
    with pytest.raises(RuntimeError, match="allocation failed"):
        renderer.set_display_settings("Light", 60)
    assert (renderer.palette_type, renderer.fps) == ("Dark", 30)
    assert renderer._generator is original
    assert renderer.set_display_settings("Light", 60)
    assert renderer._generator is not original
    assert (renderer.palette_type, renderer.fps) == ("Light", 60)


@pytest.mark.parametrize("stage", ["metadata", "renderer", "seek"])
def test_h5_source_creation_releases_file_even_with_retained_traceback(tmp_path, monkeypatch, stage):
    import h5py
    from backend.event_processing import EVENT_CD_DTYPE

    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("events", data=np.array([(1, 1, 1, 10)], dtype=EVENT_CD_DTYPE))
    files = []
    original_open = h5py.File

    def track_open(*args, **kwargs):
        handle = original_open(*args, **kwargs)
        files.append(handle)
        return handle

    def fail(*args, **kwargs):
        raise RuntimeError("creation failed")

    closed = []
    renderer = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(h5py, "File", track_open)
    monkeypatch.setattr("backend.source_factory.create_metavision_renderer", lambda *args: renderer)
    if stage == "metadata":
        monkeypatch.setattr("backend.source_factory.open_h5_events", fail)
    elif stage == "renderer":
        monkeypatch.setattr("backend.source_factory.create_metavision_renderer", fail)
    else:
        monkeypatch.setattr("backend.source_factory.H5Source.seek", fail)
    with pytest.raises(RuntimeError, match="creation failed") as retained:
        create_h5_source(str(path), 30, "Dark", None, seek_fraction=.5)
    assert retained.traceback is not None
    assert files and not files[0].id.valid
    assert closed == ([True] if stage == "seek" else [])
    path.unlink()


def test_raw_recording_obeys_sdk_boolean_result_and_does_not_restart(tmp_path):
    paths = []
    stream = SimpleNamespace(log_raw_data=lambda path: paths.append(path) or False)
    device = SimpleNamespace(get_i_events_stream=lambda: stream)
    recorder = RawRecorder(clock=lambda _: "20261002_120000", output_dir=tmp_path)
    assert not recorder.start(device)
    assert not recorder.is_recording
    stream.log_raw_data = lambda path: paths.append(path) or True
    assert recorder.start(device)
    assert recorder.start(device)
    assert len(paths) == 2


def test_expired_prediction_is_pruned_before_frame_matching():
    expired = PredictionSample(values=(.5, .5), coordinate_mode="norm", cropped=True)
    fresh = PredictionSample(values=(.6, .6), coordinate_mode="norm", cropped=True)
    buffer = {0: expired, 300001: fresh}
    assert select_prediction_for_frame(buffer, 300001, 1000) is fresh
    assert buffer == {300001: fresh}


def test_prediction_age_boundary_and_future_samples():
    sample = object()
    future = object()
    buffer = {0: sample, 400000: future}
    assert select_prediction_for_frame(buffer, 200000, 200) is sample
    assert select_prediction_for_frame(buffer, 200001, 20) is None
    assert buffer == {400000: future}


@pytest.mark.parametrize("mode, filename", [("center", "pointnet_direct.onnx"), ("ellipse", "center_custom.onnx")])
def test_launch_never_substitutes_selected_model_based_on_filename(mode, filename):
    launch = build_windows_launch("project", filename, mode, 6000, "nonce",
        center_model="default-center.onnx", ellipse_model="default-ellipse.onnx", ellipse_matrix="",
        custom_op_library="custom.dll", python_executable="python.exe", backend_executable="",
        frozen=False, is_file=lambda _: True)
    assert launch.active_model_path.endswith(filename)
    argument = "--center-model" if mode == "center" else "--ellipse-model"
    assert launch.command[launch.command.index(argument) + 1] == launch.active_model_path


def test_offline_windows_keep_epoch_microseconds_and_relative_time():
    epoch = 1650000000000000
    structured = np.array([(200, 100, epoch), (201, 101, epoch + 10000),
                           (202, 102, epoch + 20000), (203, 103, epoch + 40000)],
                          dtype=[("x", "u2"), ("y", "u2"), ("timestamp", "i8")])
    events = offline.to_plain_events(structured)
    windows = list(offline.iter_event_windows(events, 20000))
    assert events.dtype == np.int64
    assert [len(window[2]) for window in windows] == [2, 1, 1]
    assert [window[0] for window in windows] == [epoch, epoch + 20000, epoch + 40000]
    normalized = offline.normalize_for_model(windows[0][2], SimpleNamespace(roi=None), 640, 480)
    assert normalized.dtype == np.float32
    assert normalized[:, 0] == pytest.approx([0, .1])


@pytest.mark.parametrize("duration", [0, -1, .5, float("inf"), float("nan")])
def test_offline_invalid_windows_fail_instead_of_looping(duration):
    with pytest.raises(ValueError, match="microsecond"):
        list(offline.iter_event_windows(np.array([[1, 1, 10]], dtype=np.int64), duration))


def test_offline_reader_uses_tuple_sensor_resolution(monkeypatch):
    batches = [np.array([(1, 2, 10)], dtype=[("x", "u2"), ("y", "u2"), ("t", "i8")]), None]
    reader = SimpleNamespace(getEventResolution=lambda: (346, 260), getNextEventBatch=lambda: batches.pop(0))
    monkeypatch.setitem(sys.modules, "dv_processing", SimpleNamespace(io=SimpleNamespace(MonoCameraRecording=lambda _: reader)))
    events, width, height = offline.load_aedat_events("sample.aedat4")
    assert (width, height) == (346, 260)
    assert events[0].tolist() == [1, 2, 10]


def test_offline_overlay_transforms_rotated_ellipse_for_rectangular_roi(monkeypatch):
    captured = []
    monkeypatch.setattr(offline.cv2, "ellipse", lambda *args: captured.append(args))
    args = SimpleNamespace(roi=(0, 0, 400, 100))
    offline.draw_events_and_ellipse(np.empty((0, 3)), [.5, .5, .2, .1, math.pi / 4], args, 400, 100, 400, 100)
    major, minor, angle = transform_ellipse_axes(.2, .1, math.pi / 4, 400, 100)
    assert captured[0][1] == (200, 50)
    assert captured[0][2] == (int(major), int(minor)) == (63, 12)
    assert captured[0][3] == pytest.approx(math.degrees(angle))
    assert captured[0][3] == pytest.approx(8.8723358)


qtcore = sys.modules.get("PyQt6.QtCore")
real_qt = qtcore is not None and hasattr(qtcore, "__file__")


@pytest.mark.skipif(not real_qt, reason="Requires actual Qt signal delivery")
def test_camera_errors_are_reported_and_progress_uses_64bit(monkeypatch):
    from PyQt6.QtCore import QCoreApplication
    from backend.Camera import CameraThread
    from backend.api import BackendAPI

    application = QCoreApplication.instance() or QCoreApplication([])
    thread = CameraThread()
    errors, finished, unhandled = [], [], []
    monkeypatch.setattr(sys, "excepthook", lambda *args: unhandled.append(args))
    def fail():
        raise OSError("invalid playback file")
    thread.coordinator.run = fail
    thread.error_signal.connect(errors.append)
    thread.finished_signal.connect(lambda: finished.append(True))
    thread.start()
    assert thread.wait(2000)
    application.processEvents()
    assert errors == ["invalid playback file"]
    assert finished == [True]
    assert not unhandled
    progress = []
    thread.progress_signal.connect(lambda current, total: progress.append((current, total)))
    api = BackendAPI()
    api.playback_progress_signal.connect(lambda current, total: progress.append((current, total)))
    thread.progress_signal.emit(3600000000, 7200000000)
    api.playback_progress_signal.emit(3600000000, 7200000000)
    assert progress == [(3600000000, 7200000000)] * 2


@pytest.mark.skipif(not real_qt, reason="Requires actual Qt queued connections")
def test_global_exception_dispatcher_delivers_worker_error_on_gui_thread(monkeypatch):
    from PyQt6.QtCore import QCoreApplication
    from PyQt6.QtWidgets import QMessageBox
    import main

    application = QCoreApplication.instance() or QCoreApplication([])
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: shown.append(threading.get_ident()))
    # QCoreApplication has no widgets; the dispatcher only needs this lookup.
    monkeypatch.setattr(application, "activeWindow", lambda: None, raising=False)
    dispatcher = main.create_exception_dispatcher(application)
    worker = threading.Thread(target=lambda: dispatcher.error.emit("test"))
    worker.start()
    worker.join(1)
    assert shown == []
    application.processEvents()
    assert shown == [threading.get_ident()]
