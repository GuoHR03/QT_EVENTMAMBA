"""Join a QThread through completion signals without a nested event loop."""

from PyQt6.QtCore import QObject, Qt, QTimer


class AsyncThreadJoin(QObject):
    """Keep this object alive until callback(joined) runs on its owning thread."""

    def __init__(self, thread, timeout_ms, callback):
        super().__init__()
        self._thread = thread
        self._callback = callback
        self._done = False
        self._check_timer = QTimer(self)
        self._check_timer.setSingleShot(True)
        self._check_timer.timeout.connect(self._check)
        self._deadline = QTimer(self)
        self._deadline.setSingleShot(True)
        self._deadline.timeout.connect(self._timeout)
        thread.finished.connect(self._check, Qt.ConnectionType.QueuedConnection)
        self._deadline.start(max(1, int(timeout_ms)))
        # Also covers a thread that exited before the signal was connected.
        self._check_timer.start(0)

    def _check(self):
        if self._done:
            return
        if self._thread.wait(0):
            self._finish(True)
        elif self._thread.isFinished():
            # finished precedes native thread-local cleanup. Never block Qt
            # while waiting for that last part of thread teardown.
            self._check_timer.start(1)

    def _timeout(self):
        if not self._done:
            self._finish(self._thread.wait(0))

    def cancel(self):
        """Detach if the waiting event loop exits before the worker."""
        if self._done:
            return
        self._done = True
        self._callback = None
        self._deadline.stop()
        self._check_timer.stop()
        self._thread.finished.disconnect(self._check)
        self.deleteLater()

    def _finish(self, joined):
        callback = self._callback
        self.cancel()
        callback(joined)
