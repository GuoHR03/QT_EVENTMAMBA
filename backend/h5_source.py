import numpy as np

from backend.event_processing import EVENT_CD_DTYPE
from backend.settings import DEFAULT_SENSOR_HEIGHT, DEFAULT_SENSOR_WIDTH


H5_EVENT_DATASET_CANDIDATES = (
    "events",
    "CD/events",
    "cd/events",
    "events/CD",
)

H5_EVENT_GROUP_CANDIDATES = (
    "events",
    "CD",
    "cd",
)


def select_h5_event_fields(names, source="events dataset"):
    if names is None:
        names = ()
    time_key = _first_existing(names, ("t", "ts", "timestamp"))
    polarity_key = _first_existing(names, ("p", "pol", "polarity"))
    missing = [key for key in ("x", "y") if key not in names]
    if time_key is None:
        missing.append("time")
    if polarity_key is None:
        missing.append("polarity")
    if missing:
        raise ValueError(f"H5 {source} is missing fields: {', '.join(missing)}")
    return time_key, polarity_key


class H5SplitEventDataset:
    def __init__(self, group):
        time_key, polarity_key = select_h5_event_fields(group, "event group")
        self._fields = {"x": group["x"], "y": group["y"],
                        "t": group[time_key], "p": group[polarity_key]}
        if any(getattr(field, "ndim", None) != 1 for field in self._fields.values()):
            raise ValueError("H5 event fields must be one-dimensional datasets")
        if len({len(field) for field in self._fields.values()}) != 1:
            raise ValueError("H5 event fields x/y/t/p must have equal lengths")
        self.dtype = EVENT_CD_DTYPE
        self.attrs = getattr(group, "attrs", {})

    def __len__(self):
        return len(self._fields["t"])

    def read_timestamp_at(self, index):
        values = np.asarray(self._fields["t"][index:index + 1])
        if not values.size:
            return None
        _validate_field("t", values)
        return int(values[0])

    def __getitem__(self, item):
        fields = {name: np.asarray(field[item]) for name, field in self._fields.items()}
        validate_h5_event_fields(fields)
        events = np.empty(fields["x"].shape, dtype=EVENT_CD_DTYPE)
        for name, values in fields.items():
            events[name] = values
        return events


def validate_h5_event_fields(fields):
    """Reject lossy casts before converting external data to the CD ABI."""
    shape = fields["x"].shape
    for name, values in fields.items():
        if values.shape != shape or values.ndim > 1:
            raise ValueError("H5 event fields must have matching one-dimensional shapes")
        _validate_field(name, values)
    times = fields["t"]
    if times.ndim == 1 and np.any(times[1:] < times[:-1]):
        raise ValueError("H5 event timestamps must be nondecreasing")


def _validate_field(name, values):
    if values.dtype.kind not in "biuf":
        raise ValueError(f"H5 event field {name} must be numeric")
    if values.size == 0:
        return
    maximum = {"x": 65535, "y": 65535, "t": (1 << 63) - 1, "p": 1}[name]
    minimum = -1 if name == "p" else 0
    # Float64 cannot represent int64's upper bound exactly.
    upper_invalid = (values >= 2.0 ** 63) if name == "t" and values.dtype.kind == "f" else (values > maximum)
    if (not np.all(np.isfinite(values)) or np.any(values < minimum)
            or np.any(upper_invalid)
            or (values.dtype.kind == "f" and np.any(values != np.floor(values)))):
        raise ValueError(f"H5 event field {name} contains invalid or out-of-range values")


def open_h5_events(h5_file):
    for path in H5_EVENT_DATASET_CANDIDATES:
        if path in h5_file and hasattr(h5_file[path], "dtype"):
            dataset = h5_file[path]
            if dataset.dtype.names:
                if dataset.ndim != 1:
                    raise ValueError("H5 event dataset must be one-dimensional")
                return dataset

    errors = []
    for path in H5_EVENT_GROUP_CANDIDATES:
        if path in h5_file and not hasattr(h5_file[path], "dtype"):
            try:
                return H5SplitEventDataset(h5_file[path])
            except ValueError as exc:
                errors.append(str(exc))
                continue

    raise ValueError(
        "H5 file does not contain a supported event dataset. "
        "Expected structured dataset 'events' or 'CD/events', or split datasets x/y/t/p. "
        + "; ".join(errors)
    )


def h5_event_dtype_names(events_dataset):
    return events_dataset.dtype.names or ()


def h5_event_time_range(events_dataset, dtype_names=None):
    total_events = len(events_dataset)
    if total_events <= 0:
        return 0, 0

    time_key = _h5_time_key(dtype_names or h5_event_dtype_names(events_dataset))
    if time_key is None:
        return 0, 0

    start_time = _h5_event_time_at(events_dataset, 0, time_key)
    end_time = _h5_event_time_at(events_dataset, total_events - 1, time_key)
    if start_time is None or end_time is None:
        return 0, 0
    return int(start_time), int(end_time)


def h5_resolution(h5_file, events_dataset=None):
    width = _attr_int(h5_file.attrs, ("width", "sensor_width"), None)
    height = _attr_int(h5_file.attrs, ("height", "sensor_height"), None)

    attrs = getattr(events_dataset, "attrs", None)
    if attrs is not None:
        width = width or _attr_int(attrs, ("width", "sensor_width"), None)
        height = height or _attr_int(attrs, ("height", "sensor_height"), None)

    return width or DEFAULT_SENSOR_WIDTH, height or DEFAULT_SENSOR_HEIGHT


def _first_existing(group, candidates):
    for candidate in candidates:
        if candidate in group:
            return candidate
    return None


def _attr_int(attrs, names, default):
    for name in names:
        if name in attrs:
            return int(attrs[name])
    return default


def _h5_time_key(dtype_names):
    names = set(dtype_names or ())
    return _first_existing(names, ("t", "ts", "timestamp"))


def _h5_event_time_at(events_dataset, index, time_key):
    if isinstance(events_dataset, H5SplitEventDataset):
        return events_dataset.read_timestamp_at(index)
    raw_event = events_dataset[index:index + 1]
    if len(raw_event) == 0:
        return None
    times = np.asarray(raw_event[time_key])
    if times.ndim != 1:
        raise ValueError("H5 event timestamps must be one-dimensional")
    _validate_field("t", times)
    return int(times[0])
