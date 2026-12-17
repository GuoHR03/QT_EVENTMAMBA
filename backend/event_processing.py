import queue

import numpy as np

from backend.model_contract import EVENT_POINT_COUNT
# Retain the original import paths for callers of the event processing API.
from backend.playback_config import (
    NOISE_FILTER_ALIASES as NOISE_FILTER_ALIASES,
    NOISE_FILTER_DISPLAY_NAMES as NOISE_FILTER_DISPLAY_NAMES,
    normalize_noise_filter_type as normalize_noise_filter_type,
    normalize_roi as normalize_roi,
)
from backend.inference_worker_control import INFERENCE_STOP_SIGNAL


EVENT_CD_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "i1"), ("t", "<i8")])

def join_event_batches(parts):
    """Join chronological batches without copying each structured field separately."""
    if len(parts) == 1:
        return parts[0]
    if all(part.dtype == EVENT_CD_DTYPE and part.ndim == 1 and part.flags.c_contiguous
           for part in parts):
        return np.concatenate([part.view(np.uint8) for part in parts]).view(EVENT_CD_DTYPE)
    return np.concatenate(parts)


def event_field_name(events, candidates):
    names = events.dtype.names or ()
    for name in candidates:
        if name in names:
            return name
    return None


def to_event_cd(events):
    if events is None:
        return None
    if len(events) == 0:
        return np.empty(0, dtype=EVENT_CD_DTYPE)

    names = events.dtype.names or ()
    time_field = event_field_name(events, ("t", "timestamp", "ts"))
    polarity_field = event_field_name(events, ("p", "pol", "polarity"))
    if "x" not in names or "y" not in names or time_field is None or polarity_field is None:
        raise ValueError("events must have x, y, polarity and timestamp fields")

    if events.dtype == EVENT_CD_DTYPE and time_field == "t" and polarity_field == "p":
        return np.ascontiguousarray(events)

    converted = np.empty(len(events), dtype=EVENT_CD_DTYPE)
    converted["x"] = events["x"]
    converted["y"] = events["y"]
    converted["p"] = events[polarity_field]
    converted["t"] = events[time_field]
    return converted


def event_time_field(events):
    return event_field_name(events, ("t", "timestamp", "ts"))


def filter_events_by_roi(events, roi):
    if events is None or len(events) == 0 or not roi:
        return events

    x, y, width, height = roi
    mask = (
        (events["x"] >= x) & (events["x"] < x + width) &
        (events["y"] >= y) & (events["y"] < y + height)
    )
    return events[mask]


def empty_normalized_events():
    empty = np.array([], dtype=np.float32)
    return empty, empty, empty


def _normalized_times(values, bounds):
    low, high = bounds if bounds is not None else (values.min(), values.max())
    return ((values - low) / (high - low + 1e-5)) * 0.1


def downsample_roi_normalize_events(data_numpy, roi, *, time_bounds=None):
    if data_numpy is None or len(data_numpy) == 0 or not roi:
        return empty_normalized_events()

    roi_x, roi_y, roi_width, roi_height = roi
    mask = (
        (data_numpy[:, 0] >= roi_x) & (data_numpy[:, 0] < roi_x + roi_width) &
        (data_numpy[:, 1] >= roi_y) & (data_numpy[:, 1] < roi_y + roi_height)
    )
    if not np.any(mask):
        return empty_normalized_events()

    cropped = data_numpy[mask]
    x_values = (cropped[:, 0] - roi_x) / roi_width
    y_values = (cropped[:, 1] - roi_y) / roi_height
    t_values = cropped[:, 2]
    x_values = np.clip(x_values, 0.0, 1.0)
    y_values = np.clip(y_values, 0.0, 1.0)

    return x_values, y_values, _normalized_times(t_values, time_bounds)


def downsample_crop_normalize_events(data_numpy, src_width=640, src_height=480, dst_width=512, dst_height=512, *, time_bounds=None):
    if data_numpy is None or len(data_numpy) == 0:
        return empty_normalized_events()

    x_raw = data_numpy[:, 0] * (640.0 / src_width)
    y_raw = data_numpy[:, 1] * (480.0 / src_height)
    x_raw = np.clip(x_raw, 0, 640 - 1)
    y_raw = np.clip(y_raw, 0, 480 - 1)

    mask = (x_raw >= 96) & (x_raw < 608)
    if not np.any(mask):
        return empty_normalized_events()

    x_values = x_raw[mask] - 96
    y_values = y_raw[mask] + 16
    t_values = data_numpy[:, 2][mask]

    x_values = np.clip(x_values, 0, dst_width - 1)
    y_values = np.clip(y_values, 0, dst_height - 1)

    x_values = x_values / dst_width
    y_values = y_values / dst_height
    return x_values, y_values, _normalized_times(t_values, time_bounds)


def downsample_normalize_events(data_numpy, src_width=640, src_height=480, dst_width=640, dst_height=480, *, time_bounds=None):
    if data_numpy is None or len(data_numpy) == 0:
        return empty_normalized_events()

    x_values = data_numpy[:, 0] * (dst_width / src_width)
    y_values = data_numpy[:, 1] * (dst_height / src_height)
    t_values = data_numpy[:, 2]
    x_values = np.clip(x_values, 0, dst_width - 1)
    y_values = np.clip(y_values, 0, dst_height - 1)
    x_values = x_values / dst_width
    y_values = y_values / dst_height

    return x_values, y_values, _normalized_times(t_values, time_bounds)


def _sample_window(events, width, roi, full_frame, count, rng):
    # Choose ranks among eligible events before allocating the dense matrix.
    # The time range must still include eligible points omitted by sampling.
    x = events["x"]
    eligible = None
    if roi:
        left, top, w, h = roi
        y = events["y"]
        eligible = np.flatnonzero(
            (x >= left) & (x < left + w) & (y >= top) & (y < top + h)
        )
    elif not full_frame:
        # Compare in sensor coordinates when scaling is exact. Avoid creating
        # an N-element float64 array for common 320/640/1280-wide sensors.
        if width in (320, 640, 1280):
            columns = np.ascontiguousarray(x)
            left, right = 96 * width // 640, 608 * width // 640
        else:
            columns = x * (640.0 / width)
            left, right = 96, 608
        eligible = np.flatnonzero((columns >= left) & (columns < right))

    size = len(events) if eligible is None else len(eligible)
    if size < count:
        return None, None
    # When every event passed the mask, ranks already index the source.
    if size == len(events):
        eligible = None
    times = events["t"] if eligible is None else events["t"][eligible]
    bounds = (times.min(), times.max())
    if size == count:
        return events[eligible] if eligible is not None else events, bounds
    ranks = rng.choice(size, count, replace=False)
    ranks.sort()
    return events[ranks if eligible is None else eligible[ranks]], bounds


def build_inference_payload(
    events,
    width,
    height,
    roi=None,
    fallback_normalization="crop",
    target_points=EVENT_POINT_COUNT,
    timestamp=None,
    rng=None,
):
    if events is None or not len(events) or len(events) < target_points:
        return None
    time_field = event_time_field(events)
    if time_field is None:
        return None
    if timestamp is None:
        timestamp = int(events[time_field][-1])

    time_bounds = None
    if len(events) > target_points and target_points > 0:
        events, time_bounds = _sample_window(
            events, width, roi, fallback_normalization == "full",
            target_points, rng if rng is not None else np.random,
        )
        if events is None:
            return None

    nn_events = np.column_stack((events["x"], events["y"], events[time_field]))
    if roi:
        x_norm, y_norm, t_norm = downsample_roi_normalize_events(
            nn_events,
            roi,
            time_bounds=time_bounds,
        )
        cropped = True
    elif fallback_normalization == "full":
        x_norm, y_norm, t_norm = downsample_normalize_events(
            nn_events,
            src_width=width,
            src_height=height,
            time_bounds=time_bounds,
        )
        cropped = False
    else:
        x_norm, y_norm, t_norm = downsample_crop_normalize_events(
            nn_events,
            src_width=width,
            src_height=height,
            time_bounds=time_bounds,
        )
        cropped = True

    if len(x_norm) < target_points:
        return None

    clean_array = np.column_stack((t_norm, x_norm, y_norm)).astype(np.float32)
    return {
        "msg_type": "EVENTS",
        "data": clean_array,
        "timestamp": int(timestamp),
        "cropped": cropped,
    }


def _control(item):
    return item is INFERENCE_STOP_SIGNAL or (
        isinstance(item, dict) and item.get("msg_type") == "CONFIG"
    )


class LatestQueue(queue.Queue):
    """FIFO for data with atomic eviction. Control messages keep their position."""

    def discard_except(self, preserve):
        """Remove stale work without temporarily exposing an empty control queue."""
        with self.not_full:
            retained = [item for item in self.queue if preserve(item)]
            removed = len(self.queue) - len(retained)
            if removed:
                self.queue.clear()
                self.queue.extend(retained)
                self.unfinished_tasks -= removed
                if not self.unfinished_tasks:
                    self.all_tasks_done.notify_all()
                self.not_full.notify_all()

    def publish(self, payload):
        # Use the same critical section as Queue.put; a consumer cannot drain
        # the queue between checking capacity and replacing the oldest item.
        with self.not_full:
            if any(_control(item) for item in self.queue):
                return False
            if self.maxsize > 0 and self._qsize() >= self.maxsize:
                self._get()
            else:
                self.unfinished_tasks += 1
            self._put(payload)
            self.not_empty.notify()
            return True


def replace_oldest_nowait(target_queue, payload):
    if target_queue is None:
        return False

    if isinstance(target_queue, LatestQueue):
        return target_queue.publish(payload)

    # Compatibility with injected queues that expose only the public API.
    for attempt in range(3):
        try:
            target_queue.put_nowait(payload)
            return True
        except queue.Full:
            if attempt == 2:
                break
        try:
            item = target_queue.get_nowait()
        except queue.Empty:
            continue
        if _control(item):
            target_queue.put_nowait(item)
            return False
    return False


# Compatibility name for external payload producers.
put_latest = replace_oldest_nowait
