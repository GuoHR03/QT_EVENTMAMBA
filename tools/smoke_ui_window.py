"""Construct and cooperatively close the real Qt main window offscreen."""

import argparse
from contextlib import contextmanager
import logging
import json
from dataclasses import replace
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@contextmanager
def capture_playback_errors(directory):
    """Keep intentionally triggered errors in a log instead of CI stderr."""
    logger = logging.getLogger("backend.Camera")
    handlers, propagate = logger.handlers[:], logger.propagate
    handler = logging.FileHandler(str(Path(directory) / "playback_errors.log"), encoding="utf-8")
    logger.handlers = [handler]
    logger.propagate = False
    try:
        yield
    finally:
        logger.handlers = handlers
        logger.propagate = propagate
        handler.close()


def close_selection_window(window):
    from PyQt6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(10)
    poll.timeout.connect(lambda: loop.quit() if window.shutdown.ready else None)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    window.close()
    poll.start()
    timeout.start(5000)
    loop.exec()
    poll.stop()
    timeout.stop()
    if not window.shutdown.ready:
        raise RuntimeError("Model selection window did not close cooperatively")


def check_catalog_recovery(application, directory):
    """Broken catalogs must leave both runtimes' real UI usable."""
    from PyQt6.QtCore import QSettings
    from app.preferences import PreferenceStore
    from app.widget import MainWindow

    root = Path(directory) / "catalog-recovery"
    (root / "artifacts").mkdir(parents=True)
    (root / "checkpoint/eventmamba_center").mkdir(parents=True)
    (root / "artifacts/eventmamba_center.onnx").write_bytes(b"selection fixture")
    (root / "checkpoint/eventmamba_center/eventmamba_center.pth").write_bytes(b"selection fixture")
    catalog = root / "artifacts/pointnet_models.json"
    cases = [None, "{bad json", json.dumps({"schema_version": 2, "models": []}),
             json.dumps({"schema_version": 1, "models": [None]})]
    quit_on_close = application.quitOnLastWindowClosed()
    application.setQuitOnLastWindowClosed(False)
    try:
        for runtime in ("windows", "wsl"):
            for index, content in enumerate(cases):
                if content is None:
                    if catalog.exists():
                        catalog.unlink()
                else:
                    catalog.write_text(content, encoding="utf-8")
                settings = QSettings(str(root / "{}-{}.ini".format(runtime, index)), QSettings.Format.IniFormat)
                with patch.dict(os.environ, {"EVENTMAMBA_INFERENCE_RUNTIME": runtime}), patch("app.model_catalog.project_root", return_value=root):
                    window = MainWindow(preference_store=PreferenceStore(settings))
                    try:
                        if window.deployed_model_combo.count() != 2:
                            raise RuntimeError("Catalog recovery must retain the center model and placeholder")
                        if not window.log_text_edit.toPlainText():
                            raise RuntimeError("Catalog failure must be reported in the UI")
                        window.deployed_model_combo.setCurrentIndex(1)
                        suffix = ".onnx" if runtime == "windows" else ".pth"
                        if not window.controller.weights_path.endswith(suffix):
                            raise RuntimeError("Center discovery used the wrong runtime's model")
                        window.roi_settings_editor.set_selected_mode("ellipse")
                        if window.controller.weights_path is not None:
                            raise RuntimeError("Unavailable ellipse mode must clear the center path")
                        window.roi_settings_editor.set_selected_mode("center")
                        if not window.controller.weights_path.endswith(suffix):
                            raise RuntimeError("Center mode must restore its available model")
                    finally:
                        close_selection_window(window)
    finally:
        application.setQuitOnLastWindowClosed(quit_on_close)


def check_wsl_model_selection(application, directory):
    """Exercise the UI boundary without requiring WSL or training assets."""
    from PyQt6.QtCore import QSettings
    from app.preferences import PreferenceStore
    from app.widget import MainWindow

    model_path = Path(directory) / "selection_only.pth"
    model_path.write_bytes(b"model-selection fixture; not loaded")
    model = {"id": "pointnet_direct", "label": model_path.name,
             "mode": "ellipse", "path": str(model_path)}
    settings = QSettings(str(Path(directory) / "wsl_preferences.ini"), QSettings.Format.IniFormat)
    quit_on_close = application.quitOnLastWindowClosed()
    application.setQuitOnLastWindowClosed(False)
    try:
        with patch.dict(os.environ, {"EVENTMAMBA_INFERENCE_RUNTIME": "wsl"}), patch("app.model_catalog.deployed_models", return_value=[model]):
            window = MainWindow(preference_store=PreferenceStore(settings))
            window.deployed_model_combo.setCurrentIndex(1)
            window.roi_settings_editor.set_selected_mode("center")
            if window.controller.weights_path is not None:
                raise RuntimeError("WSL center without a candidate must clear the incompatible path")
            window.roi_settings_editor.set_selected_mode("ellipse")
            if window.controller.weights_path != str(model_path) or window.deployed_model_combo.currentIndex() != 1:
                raise RuntimeError("WSL must restore the remembered ellipse model from the placeholder")
            close_selection_window(window)
    finally:
        application.setQuitOnLastWindowClosed(quit_on_close)


def check_inference_feedback(window):
    before = window.predictions.buffer.copy()
    execution = {"provider": "CPUExecutionProvider", "fallback_reason": "simulated CUDA failure"}
    window.inference_results.handle({"msg_type": "STATUS", "message": "configured",
                                     "execution": execution}, 0)
    window.inference_results.handle({"msg_type": "ERROR", "message": "simulated request error"}, 0)
    if window.predictions.buffer != before:
        raise RuntimeError("Status and error responses must not count as predictions")
    if window.execution_status_label.text() != "执行设备：CPU":
        raise RuntimeError("Configuration must display the active execution device")
    if window.execution_status_label.toolTip() != execution["fallback_reason"]:
        raise RuntimeError("CPU fallback reason must be visible in the device tooltip")
    window.inference_results.handle({"msg_type": "PREDICTION", "mode": "center",
                                     "values": [.2, .3], "execution": execution}, 100)
    if window.predictions.match_frame(100) is None:
        raise RuntimeError("A valid prediction must be available for display")
    window.view_state.set_model_starting()
    if window.execution_status_label.text() != "执行设备：待确认" or window.execution_status_label.toolTip():
        raise RuntimeError("Restart must clear the previous execution device and fallback reason")
    window.view_state.set_model_stopped()
    window.predictions.clear()


def check_prediction_visibility(window):
    import numpy as np

    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QImage, QPixmap
    from app.prediction_overlay import draw_prediction

    toggle = window.prediction_checkbox
    if not toggle.isChecked() or toggle.shortcut().isEmpty():
        raise RuntimeError("Prediction display must start enabled with a shortcut")

    def render(timestamp):
        window.viewport_presenter.display_image(np.zeros((240, 320, 3), np.uint8), timestamp)
        return window.camera_image_label.pixmap().toImage()

    blank = render(0)
    with patch.object(window.ini30_ground_truth, "draw") as ground_truth:
        for mode, values in (("center", [.5, .5]), ("ellipse", [.5, .5, .2, .1, 0.0])):
            window.predictions.clear()
            window.predictions.add_result({"msg_type": "PREDICTION", "values": values}, 100, mode)
            visible = render(100)
            # Compare the displayed pixels to painting on the source image,
            # including grayscale conversion and aspect-preserving scaling.
            for shape, fmt in (((240, 320, 3), QImage.Format.Format_BGR888),
                               ((240, 320), QImage.Format.Format_Grayscale8),
                               ((240, 320, 1), QImage.Format.Format_Grayscale8)):
                frame = np.full(shape, 80, np.uint8)
                if fmt == QImage.Format.Format_BGR888:
                    frame[:, :, 0] = 155
                source = frame.copy()
                reference = QImage(source.data, 320, 240, source.strides[0], fmt)
                draw_prediction(reference, window.predictions.match_frame(100),
                                320, 240, window.viewport_presenter.ports.settings.roi)
                expected = QPixmap.fromImage(reference).scaled(
                    window.camera_image_label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation)
                window.viewport_presenter.display_image(frame, 100)
                if window.camera_image_label.pixmap().toImage() != expected.toImage():
                    raise RuntimeError(f"Changed {mode} overlay pixels for {fmt}")
            toggle.click()
            ground_truth.reset_mock()
            if visible == blank or render(101) != blank:
                raise RuntimeError(f"Prediction visibility failed for {mode}")
            ground_truth.assert_called_once()
            toggle.click()
            if render(102) != visible:
                raise RuntimeError(f"Could not restore {mode} prediction")
    window.predictions.clear()
    window.viewport_presenter.reset_frame_size()
    window.camera_image_label.clear()


def wait_camera_transition(window):
    from PyQt6.QtCore import QEventLoop, QTimer
    if not window.camera_ui.busy:
        return
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(5)
    poll.timeout.connect(lambda: loop.quit() if not window.camera_ui.busy else None)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    poll.start()
    deadline.start(5000)
    loop.exec()
    poll.stop()
    deadline.stop()
    if window.camera_ui.busy:
        raise RuntimeError("Camera transition did not complete")


def run_smoke_test(timeout_ms=15000):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from app.bootstrap import configure_runtime

    configure_runtime(str(PROJECT_ROOT / "main.py"))

    from PyQt6.QtCore import QEventLoop, QSettings, QTimer
    from PyQt6.QtWidgets import QApplication

    from app.preferences import PreferenceStore
    from app.widget import MainWindow

    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(True)
    preference_directory = tempfile.TemporaryDirectory()
    preference_settings = QSettings(
        str(Path(preference_directory.name) / "preferences.ini"),
        QSettings.Format.IniFormat,
    )
    window = MainWindow(
        preference_store=PreferenceStore(preference_settings),
    )
    check_inference_feedback(window)
    check_prediction_visibility(window)
    check_wsl_model_selection(application, preference_directory.name)
    check_catalog_recovery(application, preference_directory.name)
    if window.controller.inference_runtime_kind == "windows":
        if window.deployed_model_combo.count() != 8:
            raise RuntimeError("Deployed catalog must contain center plus six ellipse models")
        for index in range(1, window.deployed_model_combo.count()):
            window.deployed_model_combo.setCurrentIndex(index)
            model = window.deployed_model_combo.itemData(index)
            name = Path(window.controller.weights_path).name
            if window.deployed_model_combo.currentText() != name or window.weight_path_label.text() != name:
                raise RuntimeError("Model dropdown and selected model name must match the loaded filename")
            if window.settings.prediction_mode != model["mode"]:
                raise RuntimeError("Selecting a deployed model did not synchronize prediction mode")
        custom = Path(preference_directory.name) / "eye_trial.onnx"
        shutil.copy2(window.controller.weights_path, custom)
        window.inference_operation_coordinator.ports = replace(window.inference_operation_coordinator.ports, choose_weights_file=lambda: str(custom))
        window.select_weight_file()
        if window.deployed_model_combo.currentText() != "eye_trial.onnx" or window.weight_path_label.text() != "eye_trial.onnx":
            raise RuntimeError("Manual file selection retained the previous deployed model name")
        if window.deployed_model_combo.currentData()["path"] != str(custom):
            raise RuntimeError("Manual model selection retained a stale model path")
        custom_mode = window.settings.prediction_mode
        other_mode = "center" if custom_mode == "ellipse" else "ellipse"
        window.roi_settings_editor.set_selected_mode(other_mode)
        window.roi_settings_editor.set_selected_mode(custom_mode)
        if window.controller.weights_path != str(custom) or window.deployed_model_combo.currentData()["path"] != str(custom):
            raise RuntimeError("Mode switching must restore the manually selected model")
        window.deployed_model_combo.setCurrentIndex(1)
        if window.settings.prediction_mode != "center":
            raise RuntimeError("Selecting the center model did not synchronize prediction mode")
        window.inference_operation_coordinator.ports = replace(window.inference_operation_coordinator.ports, choose_weights_file=lambda: window.deployed_model_combo.itemData(2)["path"])
        window.select_weight_file()
        if window.deployed_model_combo.count() != 8 or window.deployed_model_combo.currentIndex() != 2:
            raise RuntimeError("Selecting a deployed file must remove the previous custom model entry")
        direct_index = next(index for index in range(1, window.deployed_model_combo.count()) if window.deployed_model_combo.itemData(index)["id"] == "pointnet_direct")
        window.deployed_model_combo.setCurrentIndex(direct_index)
        direct_path = window.controller.weights_path
        window.roi_settings_editor.set_selected_mode("center")
        if window.settings.prediction_mode != "center" or window.deployed_model_combo.currentData()["mode"] != "center":
            raise RuntimeError("Center radio selection must synchronize the model dropdown")
        if window.controller.weights_path == direct_path:
            raise RuntimeError("Center selection retained an ellipse model path")
        window.roi_settings_editor.set_selected_mode("ellipse")
        if window.controller.weights_path != direct_path or window.deployed_model_combo.currentIndex() != direct_index:
            raise RuntimeError("Returning to ellipse must restore its selected model")
    window.show()

    # Exercise asynchronous source-open failure with the actual SDK and window.
    import h5py
    import numpy as np
    from backend.event_processing import EVENT_CD_DTYPE
    invalid_file = Path(preference_directory.name) / "invalid.h5"
    valid_file = Path(preference_directory.name) / "valid.h5"
    with h5py.File(invalid_file, "w"):
        pass
    with h5py.File(valid_file, "w") as handle:
        handle.attrs["width"], handle.attrs["height"] = 320, 240
        handle.create_dataset("events", data=np.array([(1, 2, 1, 100), (2, 3, 0, 1100)], dtype=EVENT_CD_DTYPE))
    with capture_playback_errors(preference_directory.name):
        for path, expected_state in ((invalid_file, "failed"), (valid_file, "stopped")):
            window.controller.set_input_file(str(path))
            window.view_state.set_input_file(str(path))
            loop = QEventLoop()
            timer = QTimer()
            timer.setSingleShot(True)
            timer.timeout.connect(loop.quit)
            window.controller.backend.playback_finished_signal.connect(loop.quit)
            window.toggle_camera()
            timer.start(5000)
            loop.exec()
            timer.stop()
            window.controller.backend.playback_finished_signal.disconnect(loop.quit)
            wait_camera_transition(window)
            if window.controller.camera_state != expected_state or window.controller.is_camera_running():
                raise RuntimeError("Playback failure/retry did not finish in the expected state")
            if not window.isEnabled() or not window.start_camera_button.isEnabled():
                raise RuntimeError("Playback failure disabled the window or retry control")
    window.select_live_camera()
    wait_camera_transition(window)

    # Drive real Qt change signals while substituting only hardware state.
    # Display updates must keep the button consistent with ongoing recording.
    with patch.object(window.controller, "is_camera_running", return_value=True), patch.object(window.controller, "is_recording", return_value=True):
        window.view_state.set_recording_running()
        window.palette_combo_box.setCurrentText("Light")
        window.fps_spin_box.setValue(60)
        window.replay_speed_combo_box.setCurrentText("2x")
        if window.record_button.text() != "停止录制" or not window.record_button.isEnabled():
            raise RuntimeError("Display changes must preserve ongoing recording controls")
    window.camera_ui.refresh_camera_view_state()

    update_config = window.controller.backend.update_playback_config
    attempts = []
    def transient_failure(config):
        attempts.append(config)
        if len(attempts) == 1:
            raise RuntimeError("temporary settings failure")
        return update_config(config)
    window.controller.backend.update_playback_config = transient_failure
    try:
        previous_config = window.settings.playback_config
        mode = window.settings.prediction_mode
        window.on_settings_confirmed((10, 20, 30, 40), mode, "trail", 20000)
        if window.settings.playback_config != previous_config or not window.isEnabled():
            raise RuntimeError("Failed settings application must preserve applied state and a usable window")
        window.on_settings_confirmed((10, 20, 30, 40), mode, "trail", 20000)
        if len(attempts) != 2 or window.settings.roi != (10, 20, 30, 40):
            raise RuntimeError("Settings could not be retried through the real window")
        if window.start_camera_button.text() == "重试启动":
            raise RuntimeError("Successful retry must restore the normal camera controls")
    finally:
        window.controller.backend.update_playback_config = update_config

    timed_out = [False]

    def fail_on_timeout():
        if window.shutdown.ready:
            return
        timed_out[0] = True
        print(
            "MainWindow close timed out: phase={}, errors={}".format(
                window.shutdown.phase,
                window.shutdown.errors,
            ),
            file=sys.stderr,
            flush=True,
        )
        application.exit(2)

    QTimer.singleShot(50, window.close)
    QTimer.singleShot(max(1, int(timeout_ms)), fail_on_timeout)
    exit_code = application.exec()

    if timed_out[0]:
        return 2
    if exit_code != 0:
        return int(exit_code)
    if not window.shutdown.ready:
        print("MainWindow exited before shutdown completed", file=sys.stderr)
        return 3
    if window.inference_operation_coordinator.busy:
        print("Inference operation worker remained busy after close", file=sys.stderr)
        return 4
    if window.controller.is_camera_running():
        print("Camera remained active after close", file=sys.stderr)
        return 5
    if window.controller.is_inference_running():
        print("Inference backend remained active after close", file=sys.stderr)
        return 6

    preference_directory.cleanup()
    print("Real Qt MainWindow smoke test passed", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout-ms", type=int, default=15000)
    args = parser.parse_args()
    try:
        return run_smoke_test(args.timeout_ms)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
