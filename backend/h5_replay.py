import numpy as np

from backend.event_processing import EVENT_CD_DTYPE
from backend.h5_source import H5SplitEventDataset, select_h5_event_fields, _h5_event_time_at, validate_h5_event_fields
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
    previous_time = None
    while is_running() and current_idx < total:
        end_idx = min(current_idx + step, total)
        raw_events = dataset[current_idx:end_idx]
        # Split datasets already validate and convert at their read boundary.
        events = (raw_events if isinstance(dataset, H5SplitEventDataset)
                  else h5_events_to_event_cd(raw_events, time_key, pol_key))
        if len(events):
            if previous_time is not None and events["t"][0] < previous_time:
                raise ValueError("H5 event timestamps must be nondecreasing across batches")
            previous_time = int(events["t"][-1])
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


def h5_events_to_event_cd(raw_events, time_key, polarity_key):
    validate_h5_event_fields({"x": raw_events["x"], "y": raw_events["y"],
                              "t": raw_events[time_key], "p": raw_events[polarity_key]})
    if raw_events.dtype == EVENT_CD_DTYPE:
        return raw_events
    events = np.empty(len(raw_events), dtype=EVENT_CD_DTYPE)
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
