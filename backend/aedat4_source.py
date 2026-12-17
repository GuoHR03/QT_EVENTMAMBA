import time

from backend.event_processing import to_event_cd
from backend.event_replay import run_event_replay_loop


def run_aedat4_replay_loop(
    reader,
    event_pipeline,
    fps,
    is_running,
    replay_factor=1.0,
    replay_factor_getter=None,
    fps_getter=None,
    start_time_us=0,
    progress_callback=None,
    wait_for_stop=None,
    sleep=time.sleep,
    now=time.perf_counter,
    seek_end_us=None,
):
    run_event_replay_loop(
        _event_batches(reader, is_running, start_time_us, seek_end_us), event_pipeline, fps, is_running,
        replay_factor=replay_factor, replay_factor_getter=replay_factor_getter,
        fps_getter=fps_getter, start_time_us=start_time_us,
        progress_callback=progress_callback, wait_for_stop=wait_for_stop,
        sleep=sleep, now=now,
    )


def _event_batches(reader, is_running, start_us, end_us):
    read_range = getattr(reader, "getEventsTimeRange", None)
    if callable(read_range) and end_us is not None and start_us <= end_us < 2**63 - 1:
        # dv-processing ranges exclude the upper bound. Include the last
        # timestamp, and keep individual reads short enough for cancellation.
        cursor = start_us
        while is_running() and cursor <= end_us:
            stop = min(cursor + 50_000, end_us + 1)
            try:
                batch = read_range(cursor, stop)
            except (RuntimeError, TypeError, ValueError, OverflowError):
                if cursor != start_us:
                    raise
                break
            if batch is None:
                if cursor == start_us:
                    break
            elif not batch.isEmpty():
                yield to_event_cd(batch.numpy())
            cursor = stop
        else:
            return

    while is_running() and reader.isRunning():
        batch = reader.getNextEventBatch()
        if batch is None:
            return
        if not batch.isEmpty():
            yield to_event_cd(batch.numpy())
