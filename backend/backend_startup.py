"""Launch a backend and bind its READY handshake to the new process."""

import sys
from threading import Event
from typing import Callable, Optional

from .backend_healthcheck import StartupCancelledError, wait_for_backend_ready_with_log
from .backend_process import BackendProcess


class BackendStartup:
    def __init__(self, ready_probe: Callable = wait_for_backend_ready_with_log):
        self.ready_probe = ready_probe

    def start(self, backend: BackendProcess, command: list, project_dir: str, *,
              runtime_kind: str, host: str, port: int, timeout_s: float,
              log_path: str, instance_nonce: str, cancel_event: Event,
              frozen: Optional[bool] = None) -> dict:
        self._raise_if_cancelled(cancel_event)
        process = backend.start(command, project_dir, instance_nonce=instance_nonce)
        try:
            identity = self.ready_probe(
                host=host, port=port, timeout_s=timeout_s,
                backend_process=backend.process, log_path=log_path,
                expected_nonce=instance_nonce,
                expected_pid=expected_ready_pid(process, runtime_kind, frozen),
                cancel_event=cancel_event,
            )
        except StartupCancelledError as exc:
            # Preserve the remote WSL PID so the caller can clean up exactly.
            if exc.identity is not None:
                backend.record_backend_identity(exc.identity)
            raise
        backend.record_backend_identity(identity)
        self._raise_if_cancelled(cancel_event)
        if not backend.is_running():
            raise RuntimeError("Inference backend exited after reporting READY")
        return identity

    @staticmethod
    def _raise_if_cancelled(cancel_event: Event) -> None:
        if cancel_event.is_set():
            raise StartupCancelledError()


def expected_ready_pid(process, runtime_kind: str,
                       frozen: Optional[bool] = None) -> Optional[int]:
    """Source Windows launchers and WSL do not own the server's PID."""
    if runtime_kind != "windows":
        return None
    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    return getattr(process, "pid", None) if frozen else None
