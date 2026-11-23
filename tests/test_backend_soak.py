import pytest

from tools import smoke_packaged_backend as probe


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
