from types import SimpleNamespace

import pytest

from app.settings import AppSettings
from app.camera_ui_coordinator import CameraUiCoordinator
from app.settings_ui_coordinator import SettingsUiCoordinator, SettingsUiPorts


class Control:
    """Fail if restoration accidentally emits a connected change signal."""

    def __init__(self, blocked=False):
        self.blocked = blocked
        self.value = None

    def blockSignals(self, blocked):
        previous, self.blocked = self.blocked, blocked
        return previous

    def setCurrentText(self, value):
        assert self.blocked
        self.value = value

    def setValue(self, value):
        assert self.blocked
        self.value = value


@pytest.fixture
def scenario():
    settings = AppSettings()
    events = []
    state = {"size": (640, 480), "running": True, "infer": True, "error": None}

    def record(name):
        return lambda *args, **kwargs: events.append((name, args, kwargs))

    def apply(roi, mode, filter_type, threshold_us):
        if state["error"]:
            raise state["error"]
        previous = settings.playback_config
        settings.update_roi(roi)
        settings.update_noise_filter(filter_type, threshold_us)
        settings.update_prediction(mode)
        events.append(("apply",))
        return previous != settings.playback_config

    def select(mode):
        changed = settings.prediction_mode != mode
        settings.update_prediction(mode)
        return changed

    controller = SimpleNamespace(
        source_mode="live", input_file_path=None,
        is_camera_running=lambda: state["running"],
        is_inference_running=lambda: state["infer"],
        apply_settings=apply, apply_prediction_mode=select,
    )
    controls = [Control(), Control(True), Control()]
    capture = CameraUiCoordinator(SimpleNamespace(
        palette_combo_box=controls[0], fps_spin_box=controls[1], replay_speed_combo_box=controls[2],
    ))
    capture.sync_capture_settings = record("sync")
    capture.refresh_camera_view_state = record("refresh")
    ports = SettingsUiPorts(
        controller=controller, settings=settings,
        predictions=SimpleNamespace(clear=record("clear")),
        view_state=SimpleNamespace(set_live_camera=record("live"),
                                   set_input_file=record("file"),
                                   set_camera_error=record("error")),
        editor=SimpleNamespace(set_roi_values=record("roi"),
                               set_noise_filter_values=record("noise"),
                               set_selected_mode=record("mode")),
        capture=capture, frame_size=lambda: state["size"],
        align_model_to_mode=record("align"),
        restart_inference=record("restart"), append_log=record("log"),
        set_runtime_status=record("status"),
        warn=record("warn"),
    )
    return SettingsUiCoordinator(ports), settings, controller, state, events, controls


def test_only_valid_changed_live_roi_requires_restart(scenario):
    coordinator, settings, controller, state, *_ = scenario
    changed = (10, 20, 30, 40)
    assert coordinator.requires_camera_restart(changed)
    assert not coordinator.requires_camera_restart(settings.roi)
    assert not coordinator.requires_camera_restart((800, 800, 20, 20))
    controller.source_mode = "file"
    assert not coordinator.requires_camera_restart(changed)
    controller.source_mode = "live"
    state["running"] = False
    assert not coordinator.requires_camera_restart(changed)


def test_invalid_roi_does_not_apply_or_restart(scenario):
    coordinator, settings, _, _, events, _ = scenario
    coordinator.apply((700, 0, 10, 10), "ellipse", "trail", 20000)
    assert [event[0] for event in events] == ["warn"]
    assert settings.prediction_mode == "center"


def test_apply_aligns_new_model_before_restarting_and_clears_old_roi_results(scenario):
    coordinator, settings, _, _, events, _ = scenario
    coordinator.apply((1, 2, 30, 40), "ellipse", "trail", 20000)
    names = [event[0] for event in events]
    assert names.index("apply") < names.index("align") < names.index("restart")
    assert names.count("restart") == 1
    assert names.count("clear") == 1
    assert "refresh" in names
    assert "process" not in names
    assert settings.roi == (1, 2, 30, 40)


def test_clearing_roi_discards_predictions_without_restarting_same_mode(scenario):
    coordinator, settings, _, _, events, _ = scenario
    settings.update_roi((1, 2, 30, 40))
    coordinator.apply(None, "center", "none", settings.noise_filter_threshold_us)
    names = [event[0] for event in events]
    assert "clear" in names
    assert "restart" not in names


def test_failed_apply_does_not_restart_and_can_be_retried(scenario):
    coordinator, settings, _, state, events, _ = scenario
    state["error"] = RuntimeError("renderer failed")
    with pytest.raises(RuntimeError, match="renderer failed"):
        coordinator.apply(None, "ellipse", "trail", 20000)
    assert [event[0] for event in events] == ["sync"]
    assert settings.prediction_mode == "center"
    state["error"] = None
    coordinator.apply(None, "ellipse", "trail", 20000)
    assert events[-1][0] == "restart"


@pytest.mark.parametrize("running,file_mode", [(True, False), (False, True)])
def test_recovery_restores_controls_silently_and_preserves_signal_blocking(scenario, running, file_mode):
    coordinator, settings, controller, state, events, controls = scenario
    state["running"] = running
    controller.source_mode = "file" if file_mode else "live"
    controller.input_file_path = "new.h5" if file_mode else None
    settings.update_capture("Light", 60, 2.0)
    settings.update_prediction("ellipse")
    coordinator.recover_after_camera_failure("temporary failure")
    assert [control.value for control in controls] == ["Light", 60, "2x"]
    assert [control.blocked for control in controls] == [False, True, False]
    assert ("mode", ("ellipse",), {"emit_signal": False}) in events
    names = [event[0] for event in events]
    assert ("file" if file_mode else "live") in names
    assert ("refresh" if running else "error") in names
    assert "restart" not in names


def test_selecting_same_mode_does_not_restart_again(scenario):
    coordinator, _, _, _, events, _ = scenario
    coordinator.select_prediction_mode("ellipse")
    coordinator.select_prediction_mode("ellipse")
    names = [event[0] for event in events]
    assert names.count("align") == 2
    assert names.count("restart") == 1
