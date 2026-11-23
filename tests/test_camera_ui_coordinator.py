from types import SimpleNamespace

import pytest

from app.camera_ui_coordinator import CameraUiCoordinator, CameraUiPorts
from app.view_state import MainViewState


class FakeValueWidget:
    def __init__(self, value=None):
        self.value_data = value
        self.enabled = None
        self.text = None
        self.slider_value = 0
        self.blocked = []

    def currentText(self):
        return self.value_data

    def value(self):
        return self.value_data

    def setEnabled(self, enabled):
        self.enabled = enabled

    def setValue(self, value):
        self.slider_value = value

    def setText(self, text):
        self.text = text

    def setToolTip(self, text):
        self.tooltip = text

    def setProperty(self, name, value):
        setattr(self, name, value)

    def blockSignals(self, blocked):
        self.blocked.append(bool(blocked))

    def sliderPosition(self):
        return self.slider_value


class FakeController:
    def __init__(self):
        self.running = False
        self.source_mode = "live"
        self.camera_state = "stopped"
        self.camera_last_error = None
        self.capture_settings = []
        self.start_count = 0
        self.stop_count = 0
        self.recording_result = None
        self.recording = False
        self.display_updates = 0
        self.speed_updates = 0
        self.seek_calls = []

    def is_camera_running(self):
        return self.running

    def is_recording(self):
        return self.recording

    def update_display_settings(self):
        self.display_updates += 1

    def update_replay_factor(self):
        self.speed_updates += 1

    def sync_capture_settings(self, *settings):
        self.capture_settings.append(settings)

    def start_camera(self):
        self.start_count += 1
        self.running = True

    def stop_camera(self):
        self.stop_count += 1
        self.running = False

    def toggle_recording(self):
        return self.recording_result

    def seek_playback(self, fraction):
        self.seek_calls.append(fraction)


class FakeProgress:
    def __init__(self):
        self.begin_count = 0

    def begin_drag(self):
        self.begin_count += 1

    def reset(self):
        return SimpleNamespace(
            enabled=False,
            update_slider=True,
            slider_value=0,
            label="--:-- / --:--",
        )

    def finish_drag(self, _position):
        return SimpleNamespace(
            fraction=0.25,
            view=SimpleNamespace(
                enabled=True,
                update_slider=True,
                slider_value=2500,
                label="00:01 / 00:04",
            ),
        )


class FakeWindow:
    def __init__(self):
        self.controller = FakeController()
        self.view_state = SimpleNamespace(
            set_camera_running=lambda: self.calls.append("camera_running"),
            set_camera_stopped=lambda: self.calls.append("camera_stopped"),
            set_recording_running=lambda: self.calls.append("recording_running"),
            set_recording_stopped=lambda **kwargs: self.calls.append(
                ("recording_stopped", kwargs)
            ),
        )
        self.calls = []
        self.palette_combo_box = FakeValueWidget("Dark")
        self.fps_spin_box = FakeValueWidget(60)
        self.replay_speed_combo_box = FakeValueWidget("2x")
        self.camera_image_label = FakeValueWidget()
        self.input_file_label = FakeValueWidget()
        self.playback_progress_slider = FakeValueWidget()
        self.playback_time_label = FakeValueWidget()
        self.playback_progress = FakeProgress()
        self.predictions = SimpleNamespace(
            clear=lambda: self.calls.append("predictions_cleared")
        )


def _coordinator(window):
    return CameraUiCoordinator(
        CameraUiPorts(
            controller=window.controller,
            view_state=window.view_state,
            playback_progress=window.playback_progress,
            predictions=window.predictions,
            palette_combo_box=window.palette_combo_box,
            fps_spin_box=window.fps_spin_box,
            replay_speed_combo_box=window.replay_speed_combo_box,
            camera_image_label=window.camera_image_label,
            playback_progress_slider=window.playback_progress_slider,
            playback_time_label=window.playback_time_label,
            choose_input_file=lambda: None,
            process_events=lambda: None,
        )
    )


def test_playback_failure_preserves_error_and_displays_retry_state():
    window = FakeWindow()
    window.controller.camera_state = "failed"
    window.controller.camera_last_error = "corrupt file"
    stops = []
    window.controller.stop_camera = lambda **kwargs: stops.append(kwargs)
    window.view_state.set_camera_error = lambda: window.calls.append("camera_error")
    coordinator = _coordinator(window)
    coordinator.handle_playback_finished()
    assert stops == [{"preserve_error": True}]
    assert window.calls[-1] == "camera_error"
    assert "corrupt file" in window.camera_image_label.text
    assert window.playback_progress_slider.enabled is False


def test_camera_coordinator_starts_and_stops_through_one_entry_point():
    window = FakeWindow()
    coordinator = _coordinator(window)

    assert not hasattr(coordinator, "window")

    coordinator.toggle_camera()

    assert window.controller.start_count == 1
    assert window.controller.capture_settings == [("Dark", 60, 2.0)]
    assert "camera_running" in window.calls

    coordinator.toggle_camera()

    assert window.controller.stop_count == 1
    assert "camera_stopped" in window.calls
    assert window.camera_image_label.text == "相机未启动"


def test_camera_coordinator_applies_seek_view_and_forwards_fraction():
    window = FakeWindow()
    coordinator = _coordinator(window)

    coordinator.finish_progress_drag()

    assert window.playback_progress_slider.slider_value == 2500
    assert window.playback_time_label.text == "00:01 / 00:04"
    assert window.controller.seek_calls == [0.25]
    assert window.controller.capture_settings == [("Dark", 60, 2.0)]


@pytest.mark.parametrize("action", ["refresh_camera_view_state", "update_display_settings",
                                   "update_replay_speed", "select_live_camera"])
def test_refresh_preserves_actual_recording_state(action):
    window = FakeWindow()
    window.start_camera_button = FakeValueWidget()
    window.record_button = FakeValueWidget()
    window.view_state = MainViewState(window)
    window.controller.running = True
    window.controller.recording = True
    statuses = []
    window.set_runtime_status = lambda *args: statuses.append(args)
    coordinator = _coordinator(window)
    window.view_state.set_recording_running()

    getattr(coordinator, action)()

    assert window.controller.recording is True
    assert window.record_button.text == "停止录制"
    assert window.record_button.enabled is True
    assert statuses[-1] == ("camera", "录制中", "danger")


@pytest.mark.parametrize("source_mode,running,recording,enabled", [
    ("live", True, False, True),
    ("file", True, False, False),
    ("file", True, True, False),
    ("live", False, True, False),
])
def test_refresh_resets_recording_controls_when_recording_is_unavailable(
    source_mode, running, recording, enabled,
):
    window = FakeWindow()
    window.start_camera_button = FakeValueWidget()
    window.record_button = FakeValueWidget()
    window.view_state = MainViewState(window)
    window.controller.source_mode = source_mode
    window.controller.running = running
    window.controller.recording = recording

    _coordinator(window).refresh_camera_view_state()

    assert window.record_button.text == "录制 RAW"
    assert window.record_button.enabled is enabled
