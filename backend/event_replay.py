"""Pace offline CD event batches independently of display FPS and packet size."""

import time

import numpy as np

from backend.replay_clock import ReplayClock, frame_interval_us


_NO_ROI = object()


def run_event_replay_loop(
    event_batches, event_pipeline, fps, is_running,
    replay_factor=1.0, replay_factor_getter=None, fps_getter=None,
    start_time_us=0, progress_callback=None, wait_for_stop=None,
    sleep=time.sleep, now=time.perf_counter,
):
    frame_buffer = []
    frame_buffer_roi = _NO_ROI
    raw_buffer = None
    clock = None
    slicer = event_pipeline.inference_slicer
    inference_interval = slicer.interval_us if slicer is not None else None
    next_inference_time = None
    cursor_time_us = 0

    for events in event_batches:
        if not is_running():
            return
        if events is None or len(events) == 0:
            continue
        if start_time_us:
            events = events[events["t"] >= int(start_time_us)]
        if len(events) == 0:
            continue

        roi = event_pipeline.current_roi_snapshot()[1]
        if roi != frame_buffer_roi:
            frame_buffer = []
            raw_buffer = None
            frame_buffer_roi = roi
        raw_buffer = np.concatenate((raw_buffer, events)) if raw_buffer is not None and len(raw_buffer) else events
        if clock is None:
            first_time = int(raw_buffer["t"][0])
            cursor_time_us = first_time
            factor = replay_factor_getter() if replay_factor_getter is not None else replay_factor
            clock = ReplayClock.start(first_time, _active_frame_interval_us(fps, fps_getter), now(), factor)
            if inference_interval is not None:
                next_inference_time = first_time + inference_interval

        while len(raw_buffer) and is_running():
            frame_start = clock.next_frame_time - clock.frame_interval_us
            interval = _active_frame_interval_us(fps, fps_getter)
            if frame_start + interval <= cursor_time_us:
                # Raising FPS must start the new cadence after the played
                # cursor, rather than generating deadlines in the past.
                frame_start = cursor_time_us
            clock.reschedule_next_frame(interval, frame_start)
            boundary = clock.next_frame_time
            if next_inference_time is not None:
                boundary = min(boundary, next_inference_time)
            if int(raw_buffer["t"][-1]) < boundary:
                break
            clock.sleep_until(
                boundary, sleep, now,
                min_sleep_s=0.0,
                reset_sensor_time=boundary,
                replay_factor_getter=replay_factor_getter,
                factor_reset_sensor_time=cursor_time_us,
                wait_for_stop=wait_for_stop,
            )
            if not is_running():
                return

            snapshot = event_pipeline.current_roi_snapshot()
            if snapshot[1] != frame_buffer_roi:
                frame_buffer = []
                frame_buffer_roi = snapshot[1]
            split = int(np.searchsorted(raw_buffer["t"], boundary, side="left"))
            chunk, raw_buffer = raw_buffer[:split], raw_buffer[split:]
            processed = event_pipeline.process_events(
                chunk, render=False, roi_snapshot=snapshot, completed_until_us=boundary,
            )
            if processed is not None and len(processed):
                frame_buffer.append(processed)
            if boundary == clock.next_frame_time:
                _render_frame_buffer(frame_buffer, frame_buffer_roi, event_pipeline)
                frame_buffer = []
                clock.reschedule_next_frame(_active_frame_interval_us(fps, fps_getter), boundary)
            if next_inference_time is not None and inference_interval is not None and boundary == next_inference_time:
                next_inference_time += inference_interval
            cursor_time_us = boundary
            if progress_callback is not None:
                progress_callback(boundary)

    # Finish a short last frame at its event time, without publishing future data.
    if clock is not None and raw_buffer is not None and len(raw_buffer) and is_running():
        last_time = int(raw_buffer["t"][-1])
        clock.sleep_until(last_time, sleep, now, min_sleep_s=0.0, reset_sensor_time=last_time,
            replay_factor_getter=replay_factor_getter, factor_reset_sensor_time=cursor_time_us,
            wait_for_stop=wait_for_stop)
        if not is_running():
            return
        snapshot = event_pipeline.current_roi_snapshot()
        if snapshot[1] != frame_buffer_roi:
            frame_buffer = []
            frame_buffer_roi = snapshot[1]
        processed = event_pipeline.process_events(raw_buffer, render=False, roi_snapshot=snapshot,
            completed_until_us=last_time + 1)
        if processed is not None and len(processed):
            frame_buffer.append(processed)
        if progress_callback is not None:
            progress_callback(last_time)
    if is_running():
        _render_frame_buffer(frame_buffer, frame_buffer_roi, event_pipeline)


def _render_frame_buffer(chunks, roi, event_pipeline):
    if chunks and event_pipeline.is_roi_current(roi):
        event_pipeline.render_events(np.ascontiguousarray(np.concatenate(chunks)))


def _active_frame_interval_us(fps, fps_getter=None):
    return frame_interval_us(fps_getter() if fps_getter is not None else fps)
