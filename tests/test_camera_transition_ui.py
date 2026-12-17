from types import SimpleNamespace
import pytest

from app.camera_ui_coordinator import CameraUiCoordinator


@pytest.mark.parametrize("outcome", ["success", "timeout", "closing"])
def test_seek_resumes_only_after_async_stop(outcome):
    events, callbacks = [], []
    controller = SimpleNamespace(
        is_camera_running=lambda: True,
        stop_camera_async=lambda callback, **kwargs: callbacks.append(callback),
        resume_playback_at=lambda fraction: events.append(("seek", fraction)),
    )
    closing = False
    ui = CameraUiCoordinator(SimpleNamespace(
        controller=controller,
        shutdown_pending=lambda: False,
        close_requested=lambda: closing,
        window_enabled=lambda: True,
        set_window_enabled=lambda value: events.append(("enabled", value)),
        pause_health_check=lambda: events.append(("health", False)),
        resume_health_check=lambda: events.append(("health", True)),
        recover=lambda error: events.append(("error", error)),
    ))
    ui.prepare_progress_seek = lambda: .25
    ui.finish_progress_drag()
    assert ui.busy
    assert not any(name == "seek" for name, _ in events)
    # A second action cannot race the unfinished stop.
    ui.transition(lambda: events.append(("unexpected", True)))
    assert len(callbacks) == 1
    closing = outcome == "closing"
    callbacks[0](RuntimeError("timeout") if outcome == "timeout" else None)
    assert not ui.busy
    assert [v for name, v in events if name == "health"] == [False, True]
    assert [value for name, value in events if name == "enabled"] == [False, True]
    assert ("seek", .25) in events if outcome == "success" else ("seek", .25) not in events
    assert not any(name == "unexpected" for name, _ in events)
    assert any(name == "error" for name, _ in events) == (outcome == "timeout")
