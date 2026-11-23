from types import SimpleNamespace, MethodType
import pytest

from app.widget import MainWindow


@pytest.mark.parametrize("outcome", ["success", "timeout", "closing"])
def test_seek_resumes_only_after_async_stop(outcome):
    events, callbacks = [], []
    controller = SimpleNamespace(
        is_camera_running=lambda: True,
        stop_camera_async=lambda callback, **kwargs: callbacks.append(callback),
        resume_playback_at=lambda fraction: events.append(("seek", fraction)),
    )
    window = SimpleNamespace(
        controller=controller,
        camera_ui=SimpleNamespace(prepare_progress_seek=lambda: .25),
        _camera_action_busy=False,
        _deferred_close_requested=False,
        shutdown=SimpleNamespace(pending=False),
        isEnabled=lambda: True,
        setEnabled=lambda value: events.append(("enabled", value)),
        _inference_health_timer=SimpleNamespace(stop=lambda: None, start=lambda: None),
        settings_ui=SimpleNamespace(recover_after_camera_failure=lambda error: events.append(("error", error))),
        _run_camera_action=lambda action: action(),
    )
    window._run_camera_transition = MethodType(MainWindow._run_camera_transition, window)
    MainWindow._finish_progress_drag(window)
    assert window._camera_action_busy
    assert not any(name == "seek" for name, _ in events)
    # A second action cannot race the unfinished stop.
    window._run_camera_transition(lambda: events.append(("unexpected", True)))
    assert len(callbacks) == 1
    window._deferred_close_requested = outcome == "closing"
    callbacks[0](RuntimeError("timeout") if outcome == "timeout" else None)
    assert not window._camera_action_busy
    assert ("seek", .25) in events if outcome == "success" else ("seek", .25) not in events
    assert not any(name == "unexpected" for name, _ in events)
    assert any(name == "error" for name, _ in events) == (outcome == "timeout")
