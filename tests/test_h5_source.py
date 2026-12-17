import h5py
import numpy as np
import pytest

from backend.event_processing import EVENT_CD_DTYPE
from backend.h5_source import H5SplitEventDataset, h5_event_dtype_names, h5_resolution, open_h5_events


def test_split_batches_reuse_open_datasets():
    class Group(dict):
        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return super().__getitem__(key)

    group = Group(x=np.arange(4), y=np.arange(4), ts=np.arange(4), pol=np.zeros(4))
    dataset = H5SplitEventDataset(group)
    assert dataset[:2]["t"].tolist() == [0, 1]
    assert dataset[2:]["x"].tolist() == [2, 3]
    assert group.reads == 4


def test_seek_reads_only_time_and_finds_first_duplicate():
    from backend.h5_replay import h5_find_start_index_for_time

    class Unreadable:
        ndim = 1

        def __len__(self):
            return 5

        def __getitem__(self, index):
            raise AssertionError("seek must only read timestamps")

    fields = dict.fromkeys(("x", "y", "p"), Unreadable())
    fields["ts"] = np.array([10, 20, 20, 30, 40])
    dataset = H5SplitEventDataset(fields)
    assert h5_find_start_index_for_time(dataset, "t", 20) == 1
    assert dataset.read_timestamp_at(5) is None


@pytest.mark.parametrize("invalid", [-1, 1.5, np.nan, np.inf, 2**63])
def test_time_only_read_rejects_invalid_values(invalid):
    fields = dict.fromkeys(("x", "y", "p"), np.zeros(1))
    fields["timestamp"] = np.array([invalid])
    with pytest.raises(ValueError, match="field t"):
        H5SplitEventDataset(fields).read_timestamp_at(0)


@pytest.mark.parametrize("invalid", [-1, 1.5, np.nan, np.inf, 2**63])
def test_structured_seek_rejects_invalid_timestamp(invalid):
    from backend.h5_replay import h5_find_start_index_for_time

    times = np.array([invalid])
    events = np.zeros(1, dtype=[("ts", times.dtype)])
    events["ts"] = times
    with pytest.raises(ValueError, match="field t"):
        h5_find_start_index_for_time(events, "ts", 1)


def test_open_h5_events_finds_root_structured_dataset(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as h5_file:
        h5_file.create_dataset("events", data=np.zeros(2, dtype=EVENT_CD_DTYPE))

    with h5py.File(path, "r") as h5_file:
        dataset = open_h5_events(h5_file)

        assert len(dataset) == 2
        assert h5_event_dtype_names(dataset) == EVENT_CD_DTYPE.names


def test_open_h5_events_finds_cd_events_dataset(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as h5_file:
        group = h5_file.create_group("CD")
        group.create_dataset("events", data=np.zeros(3, dtype=EVENT_CD_DTYPE))

    with h5py.File(path, "r") as h5_file:
        dataset = open_h5_events(h5_file)

        assert len(dataset) == 3


def test_open_h5_events_supports_split_event_group(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as h5_file:
        group = h5_file.create_group("events")
        group.create_dataset("x", data=np.array([1, 2], dtype=np.uint16))
        group.create_dataset("y", data=np.array([3, 4], dtype=np.uint16))
        group.create_dataset("t", data=np.array([100, 200], dtype=np.int64))
        group.create_dataset("p", data=np.array([1, 0], dtype=np.int8))

    with h5py.File(path, "r") as h5_file:
        dataset = open_h5_events(h5_file)
        events = dataset[:]

        assert isinstance(dataset, H5SplitEventDataset)
        assert events.dtype == EVENT_CD_DTYPE
        assert events.tolist() == [(1, 3, 1, 100), (2, 4, 0, 200)]


def test_open_h5_events_reports_unsupported_layout(tmp_path):
    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as h5_file:
        h5_file.create_dataset("other", data=np.zeros(1))

    with h5py.File(path, "r") as h5_file:
        with pytest.raises(ValueError, match="supported event dataset"):
            open_h5_events(h5_file)


def test_h5_resolution_uses_attrs_or_defaults(tmp_path):
    path = tmp_path / "events.h5"
    with h5py.File(path, "w") as h5_file:
        h5_file.attrs["width"] = 320
        h5_file.attrs["height"] = 240
        h5_file.create_dataset("events", data=np.zeros(1, dtype=EVENT_CD_DTYPE))

    with h5py.File(path, "r") as h5_file:
        assert h5_resolution(h5_file, h5_file["events"]) == (320, 240)


@pytest.mark.parametrize("bad_y", [np.array([9]), np.zeros((3, 1)), np.array(9)])
def test_split_fields_reject_invalid_shapes_before_broadcast(tmp_path, bad_y):
    with h5py.File(tmp_path / "bad.h5", "w") as handle:
        group = handle.create_group("events")
        for name, values in {"x": [1, 2, 3], "y": bad_y, "t": [1, 2, 3], "p": [0, 1, 0]}.items():
            group.create_dataset(name, data=values)
        with pytest.raises(ValueError, match="equal lengths|one-dimensional"):
            open_h5_events(handle)


@pytest.mark.parametrize("field,values", [
    ("x", [-1, 2]), ("y", [65536, 2]), ("t", [20, 10]),
    ("t", [0, float("inf")]), ("x", [0.5, 2]), ("p", [0, 7]),
])
def test_split_fields_reject_lossy_conversion(field, values):
    group = {"x": np.array([1, 2]), "y": np.array([3, 4]),
             "t": np.array([100, 200]), "p": np.array([1, 0])}
    group[field] = np.array(values)
    with pytest.raises(ValueError, match="invalid|nondecreasing"):
        H5SplitEventDataset(group)[:]
