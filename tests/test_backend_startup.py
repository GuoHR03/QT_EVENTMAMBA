from threading import Event
from types import SimpleNamespace
from dataclasses import replace

import pytest

from backend.backend_healthcheck import StartupCancelledError
from backend.backend_process import BackendProcess
from backend.backend_startup import BackendStartup
from backend.inference_backend_runtime import InferenceRuntimeSettings
from backend.inference_service import InferenceService


class FakeBackend(BackendProcess):
    def __init__(self):
        self.process = None
        self.identities = []
        self.running = True
        self.commands = []
        self.stop_count = 0

    def start(self, command, cwd, instance_nonce=None):
        self.commands.append((command, cwd, instance_nonce))
        self.running = True
        self.process = SimpleNamespace(pid=1234)
        return self.process

    def record_backend_identity(self, identity):
        self.identities.append(identity)

    def is_running(self):
        return self.running

    def kill_stale(self):
        pass

    def stop(self):
        self.stop_count += 1
        self.running = False
        self.process = None


def start(backend, probe, cancel=None, runtime="windows", frozen=False):
    return BackendStartup(probe).start(
        backend, ["backend"], "project", runtime_kind=runtime,
        host="127.0.0.1", port=5555, timeout_s=30,
        log_path="backend.log", instance_nonce="nonce",
        cancel_event=cancel if cancel is not None else Event(), frozen=frozen,
    )


@pytest.mark.parametrize("runtime,frozen,pid", [
    ("windows", False, None), ("windows", True, 1234), ("wsl", True, None),
])
def test_readiness_is_bound_to_launch_nonce_and_only_stable_server_pid(runtime, frozen, pid):
    backend = FakeBackend()
    identity = {"pid": 9876, "instance_nonce": "nonce"}
    calls = []

    def probe(**kwargs):
        calls.append(kwargs)
        return identity

    assert start(backend, probe, runtime=runtime, frozen=frozen) == identity
    assert backend.identities == [identity]
    assert calls[0]["expected_nonce"] == "nonce"
    assert calls[0]["expected_pid"] == pid
    assert calls[0]["backend_process"] is backend.process


def test_cancelled_before_launch_does_not_spawn_a_process():
    backend, cancel = FakeBackend(), Event()
    cancel.set()
    with pytest.raises(StartupCancelledError):
        start(backend, lambda **kwargs: pytest.fail("probe must not run"), cancel)
    assert backend.commands == []


@pytest.mark.parametrize("probe_raises", [True, False])
def test_cancellation_preserves_ready_identity_for_exact_cleanup(probe_raises):
    backend, cancel = FakeBackend(), Event()
    identity = {"pid": 9876}

    def probe(**kwargs):
        cancel.set()
        if probe_raises:
            raise StartupCancelledError(identity=identity)
        return identity

    with pytest.raises(StartupCancelledError):
        start(backend, probe, cancel, runtime="wsl")
    assert backend.identities == [identity]


def test_backend_exit_after_ready_is_reported_as_failure():
    backend = FakeBackend()

    def probe(**kwargs):
        backend.running = False
        return {"pid": 9876}

    with pytest.raises(RuntimeError, match="exited after reporting READY"):
        start(backend, probe)
    assert backend.identities == [{"pid": 9876}]


def service_with_probe(tmp_path, probe):
    runtime = replace(
        InferenceRuntimeSettings.from_environment({}), kind="windows",
        windows_python="python.exe", center_onnx_model="center.onnx",
        selective_scan_dll="scan.dll",
    )
    for name in ("python.exe", "windows_backend.py", "center.onnx", "scan.dll"):
        (tmp_path / name).touch()
    backend = FakeBackend()
    service = InferenceService(
        None, runtime_settings=runtime, backend_process=backend,
        backend_startup=BackendStartup(probe),
    )
    service._runtime_root_dir = lambda: str(tmp_path)
    service._is_frozen_ui = lambda: False
    return service, backend


@pytest.mark.parametrize("cancelled", [False, True])
def test_service_owns_cleanup_when_injected_startup_fails(tmp_path, cancelled):
    identity = {"pid": 9876}

    def probe(**kwargs):
        if cancelled:
            raise StartupCancelledError(identity=identity)
        raise TimeoutError("READY timeout")

    service, backend = service_with_probe(tmp_path, probe)
    with pytest.raises(StartupCancelledError if cancelled else TimeoutError):
        service.start_backend("center.onnx", "center")
    assert backend.stop_count == 1
    assert backend.process is None
    assert service.state == ("stopped" if cancelled else "failed")
    assert backend.identities == ([identity] if cancelled else [])


def test_service_keeps_backend_and_network_startup_as_separate_phases(tmp_path):
    identity = {"pid": 9876}
    service, backend = service_with_probe(tmp_path, lambda **kwargs: identity)
    assert service.start_backend("center.onnx", "center") == identity
    assert service.network_thread is None
    assert service.state == "starting"
    assert service.active_model_path == str(tmp_path / "center.onnx")
    service.stop_backend()
    assert service.state == "stopped"
    assert backend.stop_count == 1
