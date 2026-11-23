"""Bounded Qt-thread joining that keeps the UI event loop responsive."""

from threading import local


_WAIT_CONTEXT = local()


def ui_thread_wait_in_progress():
    return bool(getattr(_WAIT_CONTEXT, "depth", 0))


def wait_for_thread(thread, timeout_ms):
    from PyQt6.QtCore import QCoreApplication, QEventLoop, QThread, QTimer

    app = QCoreApplication.instance()
    if (not isinstance(thread, QThread) or app is None
            or QThread.currentThread() != app.thread()):
        return thread.wait(timeout_ms)
    if thread.wait(0):
        return True

    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(10)
    deadline = QTimer()
    deadline.setSingleShot(True)
    joined = [False]

    def check_finished():
        if thread.wait(0):
            joined[0] = True
            loop.quit()

    poll.timeout.connect(check_finished)
    deadline.timeout.connect(loop.quit)
    _WAIT_CONTEXT.depth = getattr(_WAIT_CONTEXT, "depth", 0) + 1
    try:
        poll.start()
        deadline.start(max(1, int(timeout_ms)))
        # Timers, queued results and repainting continue, but user input cannot
        # start another operation while the caller's transition is unfinished.
        loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        return joined[0] or thread.wait(0)
    finally:
        poll.stop()
        deadline.stop()
        _WAIT_CONTEXT.depth -= 1
