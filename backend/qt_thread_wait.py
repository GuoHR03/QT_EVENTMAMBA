"""Bounded Qt-thread joining that keeps the UI event loop responsive."""

from threading import local


_WAIT_CONTEXT = local()


def ui_thread_wait_in_progress():
    return bool(getattr(_WAIT_CONTEXT, "depth", 0))


def request_thread_stop(thread, default_timeout_ms):
    thread.stop()
    interrupt = getattr(thread, "requestInterruption", None)
    if callable(interrupt):
        interrupt()
    return max(1, int(getattr(thread, "cooperative_stop_timeout_ms", default_timeout_ms)))


def defer_stop_completion(completed):
    from PyQt6.QtCore import QTimer

    QTimer.singleShot(0, lambda: completed(None))


def wait_for_thread_async(thread, timeout_ms, callback):
    from backend.qt_thread_join import AsyncThreadJoin

    return AsyncThreadJoin(thread, timeout_ms, callback)


def wait_for_thread(thread, timeout_ms):
    from PyQt6.QtCore import QCoreApplication, QEventLoop, QThread

    app = QCoreApplication.instance()
    if (not isinstance(thread, QThread) or app is None
            or QThread.currentThread() != app.thread()):
        return thread.wait(timeout_ms)
    if thread.wait(0):
        return True

    loop = QEventLoop()
    joined = False

    def completed(success):
        nonlocal joined
        joined = success
        loop.quit()

    join = wait_for_thread_async(thread, timeout_ms, completed)
    _WAIT_CONTEXT.depth = getattr(_WAIT_CONTEXT, "depth", 0) + 1
    try:
        # Timers, queued results and repainting continue, but user input cannot
        # start another operation while the caller's transition is unfinished.
        loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        return joined or thread.wait(0)
    finally:
        join.cancel()
        _WAIT_CONTEXT.depth -= 1
