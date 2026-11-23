import numpy as np

from backend.event_processing import EVENT_CD_DTYPE
from backend.h5_source import _first_existing, _h5_event_time_at
from backend.event_replay import run_event_replay_loop


def run_h5_replay_loop(
    events_dataset,
    dtype_names,
    fps,
    is_running,
    handle_frame_events,
    now,
    sleep,
    replay_factor=1.0,
    replay_factor_getter=None,
    fps_getter=None,
    start_time_us=0,
    progress_callback=None,
    wait_for_stop=None,
    step=5000,
    event_pipeline=None,
):
    time_key, pol_key = select_h5_event_fields(dtype_names)
    current_idx = h5_find_start_index_for_time(events_dataset, time_key, start_time_us)
    pipeline = event_pipeline if event_pipeline is not None else _FrameCallbackPipeline(handle_frame_events)
    run_event_replay_loop(
        _event_batches(events_dataset, current_idx, max(1, int(step)), time_key, pol_key, is_running),
        pipeline, fps, is_running,
        replay_factor=replay_factor, replay_factor_getter=replay_factor_getter,
        fps_getter=fps_getter, start_time_us=start_time_us,
        progress_callback=progress_callback, wait_for_stop=wait_for_stop,
        sleep=sleep, now=now,
    )


def _event_batches(dataset, current_idx, step, time_key, pol_key, is_running):
    total = len(dataset)
    while is_running() and current_idx < total:
        end_idx = min(current_idx + step, total)
        events = h5_events_to_event_cd(dataset[current_idx:end_idx], time_key, pol_key)
        current_idx = end_idx
        yield events


class _FrameCallbackPipeline:
    """Preserve the plain frame callback API for standalone replay callers."""

    inference_slicer = None

    def __init__(self, callback):
        self.callback = callback

    def current_roi_snapshot(self):
        return None, None

    def is_roi_current(self, roi):
        return True

    def process_events(self, events, **kwargs):
        return events

    def render_events(self, events):
        self.callback(events)


def select_h5_event_fields(dtype_names):
    names = set(dtype_names or ())
    time_key = _first_existing(names, ("t", "ts", "timestamp"))
    polarity_key = _first_existing(names, ("p", "pol", "polarity"))
    missing = []
    if "x" not in names:
        missing.append("x")
    if "y" not in names:
        missing.append("y")
    if time_key is None:
        missing.append("time")
    if polarity_key is None:
        missing.append("polarity")
    if missing:
        raise ValueError(f"H5 events dataset is missing fields: {', '.join(missing)}")
    return time_key, polarity_key


def h5_events_to_event_cd(raw_events, time_key, polarity_key):
    events = np.zeros(len(raw_events), dtype=EVENT_CD_DTYPE)
    events["x"] = raw_events["x"]
    events["y"] = raw_events["y"]
    events["p"] = raw_events[polarity_key]
    events["t"] = raw_events[time_key]
    return events


def h5_find_start_index_for_time(events_dataset, time_key, start_time_us):
    total_events = len(events_dataset)
    if total_events <= 0 or start_time_us <= 0:
        return 0

    first_time = _h5_event_time_at(events_dataset, 0, time_key)
    if first_time is None or start_time_us <= first_time:
        return 0

    last_time = _h5_event_time_at(events_dataset, total_events - 1, time_key)
    if last_time is None:
        return 0
    if start_time_us > last_time:
        return total_events

    left = 0
    right = total_events
    while left < right:
        mid = (left + right) // 2
        timestamp = _h5_event_time_at(events_dataset, mid, time_key)
        if timestamp is None or timestamp < start_time_us:
            left = mid + 1
        else:
            right = mid
    return left


def split_events_for_frame(events, next_frame_target_time):
    if len(events) == 0:
        return events, events, False

    over_time_indices = np.where(events["t"] >= next_frame_target_time)[0]
    if len(over_time_indices) == 0:
        return events, events[:0], False

    split_idx = int(over_time_indices[0])
    return events[:split_idx], events[split_idx:], True
