"""Qt/ZMQ transport construction kept outside inference lifecycle policy."""

from backend.qt_thread_wait import request_thread_stop, wait_for_thread


def create_network_thread(
    frame_queue,
    host,
    port,
    request_timeout_ms,
    result_callback,
    start_paused=False,
):
    from backend.NetworkThread import NetworkThread

    thread = NetworkThread(
        frame_queue,
        host=host,
        port=port,
        request_timeout_ms=request_timeout_ms,
    )
    thread.result_signal.connect(result_callback)
    if start_paused:
        thread.invalidate_generation()
    return thread


def request_network_stop(thread):
    return request_thread_stop(thread, 2500)


def finish_network_stop(thread, joined):
    if not joined:
        raise RuntimeError(
            "Inference network thread did not stop cooperatively; "
            "the live handle was retained for a safe retry"
        )
    thread.deleteLater()


def stop_network_thread(thread):
    if thread is None:
        return True
    timeout_ms = request_network_stop(thread)
    # isRunning() can turn false before native thread cleanup completes.
    finish_network_stop(thread, wait_for_thread(thread, timeout_ms))
    return True
