import pytest

from tools import smoke_packaged_backend as probe
from tools.soak_ui_replay import ReplayProgress, _release_test_log


def test_temporary_log_retries_only_sharing_violation(monkeypatch):
    from unittest.mock import Mock

    log = Mock()
    error = PermissionError()
    error.winerror = 32
    log.unlink.side_effect = [error, None]
    monkeypatch.setattr("tools.soak_ui_replay.time.sleep", lambda _: None)
    _release_test_log(log)
    assert log.unlink.call_count == 2
    log.unlink.side_effect = PermissionError()
    with pytest.raises(PermissionError):
        _release_test_log(log)


@pytest.mark.parametrize("missing", ["frames", "predictions", "overlays"])
def test_ui_replay_rejects_stalled_output_after_initial_success(missing):
    progress = ReplayProgress(0, True, 5)
    stats = dict(frames=1, predictions=1, overlays=1)
    progress.check(1, stats)
    with pytest.raises(RuntimeError, match=missing):
        progress.check(6, {key: 1 if key == missing else 10 for key in stats})


def test_new_replay_cannot_reuse_previous_overlay_count():
    progress = ReplayProgress(0, True, 5)
    progress.check(1, dict(frames=1, predictions=1, overlays=1), completed=True)
    with pytest.raises(RuntimeError, match="overlays"):
        progress.check(2, dict(frames=2, predictions=2, overlays=1), completed=True)


def test_soak_checks_both_modes_and_execution_feedback(monkeypatch):
    ticks = iter([0.0] * 201 + [1.0, 1.0])
    monkeypatch.setattr(probe.time, "monotonic", lambda: next(ticks))
    configured = []
    monkeypatch.setattr(probe, "configure_mode", lambda socket, mode: configured.append(mode))
    def predict(socket, events, mode):
        return {"values": [0.5] * (2 if mode == "center" else 5),
                "execution": {"provider": "CUDAExecutionProvider"}}
    monkeypatch.setattr(probe, "request_prediction", predict)
    report = probe.soak_backend(None, None, 1.0)
    assert report["predictions"] == {"center": 100, "ellipse": 100}
    assert configured == ["center", "ellipse"]
    assert report["providers"] == ["CUDAExecutionProvider"]


@pytest.mark.parametrize("response", [
    {"values": [0.5, 0.5]},
    {"values": [float("nan"), 0.5], "execution": {"provider": "CPUExecutionProvider"}},
])
def test_soak_rejects_invalid_output(monkeypatch, response):
    monkeypatch.setattr(probe.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(probe, "configure_mode", lambda *args: None)
    monkeypatch.setattr(probe, "request_prediction", lambda *args: response)
    with pytest.raises(RuntimeError):
        probe.soak_backend(None, None, 1.0)
