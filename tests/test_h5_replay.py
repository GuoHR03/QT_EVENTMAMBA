import queue
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from backend.event_processing import EVENT_CD_DTYPE
from backend.event_pipeline import EventPipeline
from backend.h5_replay import (
    h5_find_start_index_for_time,
    h5_events_to_event_cd,
    run_h5_replay_loop,
    select_h5_event_fields,
    split_events_for_frame,
)


def test_select_h5_event_fields_prefers_short_names():
    assert select_h5_event_fields(("x", "y", "p", "t")) == ("t", "p")


def test_select_h5_event_fields_accepts_aliases():
    assert select_h5_event_fields(("x", "y", "polarity", "timestamp")) == ("timestamp", "polarity")
    assert select_h5_event_fields(("x", "y", "pol", "ts")) == ("ts", "pol")


def test_select_h5_event_fields_reports_missing_fields():
    with pytest.raises(ValueError, match="x, time"):
        select_h5_event_fields(("y", "p"))


def test_h5_events_to_event_cd_converts_dtype():
    raw = np.array(
        [(1, 2, 100, 1), (3, 4, 200, 0)],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )

    converted = h5_events_to_event_cd(raw, "timestamp", "polarity")

    assert converted.dtype == EVENT_CD_DTYPE
    assert converted.tolist() == [(1, 2, 1, 100), (3, 4, 0, 200)]


def test_h5_find_start_index_for_time_uses_first_event_at_or_after_target():
    dataset = np.array(
        [
            (1, 1, 100, 1),
            (2, 2, 200, 1),
            (3, 3, 500, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )

    assert h5_find_start_index_for_time(dataset, "timestamp", 201) == 2
    assert h5_find_start_index_for_time(dataset, "timestamp", 500) == 2
    assert h5_find_start_index_for_time(dataset, "timestamp", 999) == 3


def test_split_events_for_frame_without_boundary_keeps_batch():
    events = np.array([(1, 1, 1, 100), (2, 2, 1, 150)], dtype=EVENT_CD_DTYPE)

    frame_part, remainder, reached = split_events_for_frame(events, 200)

    assert reached is False
    assert frame_part.tolist() == events.tolist()
    assert len(remainder) == 0


def test_split_events_for_frame_at_boundary():
    events = np.array([(1, 1, 1, 100), (2, 2, 1, 250), (3, 3, 1, 300)], dtype=EVENT_CD_DTYPE)

    frame_part, remainder, reached = split_events_for_frame(events, 250)

    assert reached is True
    assert frame_part.tolist() == [(1, 1, 1, 100)]
    assert remainder.tolist() == [(2, 2, 1, 250), (3, 3, 1, 300)]


def test_run_h5_replay_loop_emits_frames_and_sleeps():
    dataset = np.array(
        [
            (1, 1, 100000, 1),
            (2, 2, 110000, 1),
            (3, 3, 130000, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    emitted = []
    sleeps = []
    current_time = [0.0]

    def fake_sleep(duration):
        sleeps.append(duration)
        current_time[0] += duration

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: True,
        handle_frame_events=lambda events: emitted.append(events.copy()),
        now=lambda: current_time[0],
        sleep=fake_sleep,
        step=2,
    )

    assert [frame.tolist() for frame in emitted] == [
        [(1, 1, 1, 100000), (2, 2, 1, 110000)],
        [(3, 3, 0, 130000)],
    ]
    assert sleeps == [pytest.approx(0.02), pytest.approx(0.01)]


def test_run_h5_replay_loop_applies_replay_factor():
    dataset = np.array(
        [
            (1, 1, 100000, 1),
            (2, 2, 110000, 1),
            (3, 3, 130000, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    sleeps = []
    current_time = [0.0]

    def fake_sleep(duration):
        sleeps.append(duration)
        current_time[0] += duration

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: True,
        handle_frame_events=lambda events: None,
        now=lambda: current_time[0],
        sleep=fake_sleep,
        replay_factor=2.0,
        step=2,
    )

    assert sleeps == [pytest.approx(0.01), pytest.approx(0.005)]


def test_run_h5_replay_loop_updates_replay_factor_while_running():
    dataset = np.array(
        [
            (1, 1, 100000, 1),
            (2, 2, 110000, 1),
            (3, 3, 130000, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    replay_factor = [1.0]
    sleeps = []
    current_time = [0.0]

    def fake_sleep(duration):
        sleeps.append(duration)
        current_time[0] += duration
        replay_factor[0] = 2.0

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: True,
        handle_frame_events=lambda events: None,
        now=lambda: current_time[0],
        sleep=fake_sleep,
        replay_factor_getter=lambda: replay_factor[0],
        step=2,
    )

    assert sleeps == [pytest.approx(0.02), pytest.approx(0.005)]


def test_run_h5_replay_loop_updates_fps_while_running():
    dataset = np.array(
        [
            (1, 1, 100000, 1),
            (2, 2, 110000, 1),
            (3, 3, 130000, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    fps = [50]
    sleeps = []
    current_time = [0.0]

    def fake_sleep(duration):
        sleeps.append(duration)
        current_time[0] += duration
        fps[0] = 100

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: True,
        handle_frame_events=lambda events: None,
        now=lambda: current_time[0],
        sleep=fake_sleep,
        fps_getter=lambda: fps[0],
        step=2,
    )

    assert sleeps == [pytest.approx(0.02), pytest.approx(0.01)]


def test_run_h5_replay_loop_honors_stop_callback():
    dataset = np.array(
        [(1, 1, 100, 1), (2, 2, 200, 1)],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    emitted = []

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: False,
        handle_frame_events=lambda events: emitted.append(events.copy()),
        now=lambda: 0.0,
        sleep=lambda _: None,
    )

    assert emitted == []


def test_run_h5_replay_loop_stop_wait_interrupts_replay_delay():
    dataset = np.array(
        [
            (1, 1, 100000, 1),
            (2, 2, 110000, 1),
            (3, 3, 130000, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    running = [True]
    emitted = []
    waits = []

    def wait_for_stop(timeout):
        waits.append(timeout)
        running[0] = False
        return True

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: running[0],
        handle_frame_events=lambda events: emitted.append(events.copy()),
        now=lambda: 0.0,
        sleep=lambda _duration: pytest.fail("blocking sleep must not be used"),
        wait_for_stop=wait_for_stop,
        step=2,
    )

    assert emitted == []
    assert waits == [pytest.approx(0.02)]


def test_run_h5_replay_loop_starts_from_target_time_and_reports_progress():
    dataset = np.array(
        [
            (1, 1, 100000, 1),
            (2, 2, 110000, 1),
            (3, 3, 130000, 0),
        ],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )
    emitted = []
    progress = []

    run_h5_replay_loop(
        events_dataset=dataset,
        dtype_names=dataset.dtype.names,
        fps=50,
        is_running=lambda: True,
        handle_frame_events=lambda events: emitted.append(events.copy()),
        now=lambda: 0.0,
        sleep=lambda _: None,
        start_time_us=120000,
        progress_callback=lambda timestamp: progress.append(timestamp),
    )

    assert [frame.tolist() for frame in emitted] == [[(3, 3, 0, 130000)]]
    assert progress == [130000]


class CountingDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        self.rows_read = 0

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        rows = self.dataset[item]
        self.rows_read += len(rows)
        return rows


def timed_events(epoch=0):
    times = np.concatenate((np.arange(0, 60000, 10), np.arange(60000, 600001, 20000)))
    events = np.zeros(len(times), dtype=EVENT_CD_DTYPE)
    events["x"], events["y"], events["p"], events["t"] = 20, 20, 1, times + epoch
    return events


def playback_pipeline(frames, windows, **kwargs):
    return EventPipeline(
        roi_getter=lambda: None,
        noise_filter=SimpleNamespace(apply=lambda events: events),
        renderer=SimpleNamespace(process_events=lambda events: frames.append(events.copy())),
        inference_queue=windows, inference_interval_us=20000, **kwargs,
    )


@pytest.mark.parametrize("fps", [1, 30, 240])
@pytest.mark.parametrize("step", [257, 10000])
@pytest.mark.parametrize("epoch", [0, 1650000000000000])
def test_h5_real_file_paces_windows_and_reads_each_row_once(tmp_path, fps, step, epoch):
    events = timed_events(epoch)
    path = tmp_path / "timed.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("events", data=events, compression="gzip")
    frames, deliveries, progress = [], [], []
    windows = queue.Queue()
    clock = [0.0]

    def drain():
        while not windows.empty():
            deliveries.append((clock[0], windows.get_nowait()))

    def sleep(seconds):
        drain()
        clock[0] += seconds

    pipeline = playback_pipeline(frames, windows)
    with h5py.File(path, "r") as handle:
        counted = CountingDataset(handle["events"])
        run_h5_replay_loop(counted, EVENT_CD_DTYPE.names, fps, lambda: True,
            pipeline.process_events, lambda: clock[0], sleep, step=step,
            event_pipeline=pipeline, progress_callback=lambda stamp: progress.append((clock[0], stamp)))
        assert counted.rows_read == len(events)
    drain()
    assert np.array_equal(np.concatenate(frames), events)
    dense = [(when, window) for when, window in deliveries if len(window) >= 1024]
    assert [len(window) for when, window in dense] == [2000, 2000, 2000]
    assert dense[0][0] == pytest.approx(.02)
    assert all(when + 1e-9 >= (int(window["t"][-1]) - epoch) / 1e6 for when, window in deliveries)
    assert all(when + 1e-9 >= (stamp - epoch) / 1e6 for when, stamp in progress)
    assert progress[-1][1] == epoch + 600000
    assert clock[0] == pytest.approx(.6)


def test_display_only_skips_inference_deadlines_and_joins_fragments_once(monkeypatch):
    events = np.zeros(1000, dtype=EVENT_CD_DTYPE)
    events["t"] = np.arange(1000) * 100
    frames, progress, joins = [], [], []
    windows = queue.Queue()
    clock = [0.0]
    pipeline = playback_pipeline(frames, windows, analysis_enabled=lambda: False)
    concat = np.concatenate

    def track(parts):
        joins.append(len(parts))
        return concat(parts)

    monkeypatch.setattr(np, "concatenate", track)
    run_h5_replay_loop(events, events.dtype.names, 30, lambda: True,
        pipeline.process_events, lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s),
        step=10, event_pipeline=pipeline, progress_callback=progress.append)
    assert progress == [33333, 66666, 99900]
    assert windows.empty()
    assert len(joins) == len(frames) == 3
    np.testing.assert_array_equal(concat(frames), events)


def test_inference_can_start_and_stop_mid_replay_without_changing_display():
    events = np.zeros(2000, dtype=EVENT_CD_DTYPE)
    events["t"] = np.arange(2000) * 100
    frames, progress = [], []
    windows = queue.Queue()
    active = [False]
    clock = [0.0]
    pipeline = playback_pipeline(frames, windows, analysis_enabled=lambda: active[0])

    def advance(stamp):
        progress.append(stamp)
        active[0] = 50000 <= stamp < 100000

    run_h5_replay_loop(events, events.dtype.names, 20, lambda: True,
        pipeline.process_events, lambda: clock[0], lambda s: clock.__setitem__(0, clock[0] + s),
        step=73, event_pipeline=pipeline, progress_callback=advance)
    assert progress == [50000, 70000, 90000, 100000, 150000, 199900]
    np.testing.assert_array_equal(windows.get_nowait(), events[500:700])
    np.testing.assert_array_equal(windows.get_nowait(), events[700:900])
    assert windows.empty()
    np.testing.assert_array_equal(np.concatenate(frames), events)


def test_h5_stop_during_first_wait_emits_no_future_data():
    frames, progress = [], []
    running = [True]
    windows = queue.Queue()
    pipeline = playback_pipeline(frames, windows)
    run_h5_replay_loop(timed_events(), EVENT_CD_DTYPE.names, 1, lambda: running[0],
        pipeline.process_events, lambda: 0.0, lambda _: pytest.fail("must use stop wait"),
        event_pipeline=pipeline, wait_for_stop=lambda seconds: running.__setitem__(0, False),
        progress_callback=progress.append)
    assert frames == progress == []
    assert windows.empty()


@pytest.mark.parametrize("initial_fps", [1, 30])
def test_h5_dynamic_speed_and_fps_keep_monotonic_paced_progress(initial_fps):
    frames, progress = [], []
    clock, speed, fps = [0.0], [1.0], [initial_fps]
    windows = queue.Queue()
    pipeline = playback_pipeline(frames, windows)

    def sleep(seconds):
        clock[0] += seconds
        speed[0], fps[0] = 2.0, 240

    events = timed_events()
    run_h5_replay_loop(events, EVENT_CD_DTYPE.names, initial_fps, lambda: True,
        pipeline.process_events, lambda: clock[0], sleep, event_pipeline=pipeline,
        replay_factor_getter=lambda: speed[0], fps_getter=lambda: fps[0], progress_callback=progress.append)
    assert progress == sorted(progress)
    assert progress[-1] == 600000
    assert clock[0] == pytest.approx(.31)
    assert np.array_equal(np.concatenate(frames), events)


@pytest.mark.parametrize("start", [60000, 601000])
def test_h5_seek_does_not_replay_events_before_target(start):
    frames, progress = [], []
    clock = [0.0]
    events = timed_events()
    run_h5_replay_loop(events, EVENT_CD_DTYPE.names, 1, lambda: True, frames.append,
        lambda: clock[0], lambda seconds: clock.__setitem__(0, clock[0] + seconds),
        start_time_us=start, progress_callback=progress.append, step=17)
    if start > 600000:
        assert frames == progress == []
    else:
        assert np.array_equal(np.concatenate(frames), events[events["t"] >= start])
        assert progress[-1] == 600000
        assert clock[0] == pytest.approx(.54)


def test_h5_short_tail_and_empty_file_have_no_extra_frame_delay():
    clock = [0.0]
    frames = []
    events = np.array([(1, 1, 1, 0), (2, 2, 1, 10000)], dtype=EVENT_CD_DTYPE)
    for data in (events, events[:0]):
        run_h5_replay_loop(data, EVENT_CD_DTYPE.names, 1, lambda: True, frames.append,
            lambda: clock[0], lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    assert clock[0] == pytest.approx(.01)
    assert len(frames) == 1
    assert np.array_equal(frames[0], events)


def test_replay_rejects_timestamp_reversal_between_batches():
    from backend.h5_replay import _event_batches
    events = np.zeros(4, dtype=EVENT_CD_DTYPE)
    events["t"] = [100, 200, 150, 300]
    batches = _event_batches(events, 0, 2, "t", "p", lambda: True)
    next(batches)
    with pytest.raises(ValueError, match="across batches"):
        next(batches)


def test_split_replay_validates_once_and_returns_converted_batch(monkeypatch):
    from backend.h5_source import H5SplitEventDataset
    from backend import h5_source, h5_replay
    fields = {"x": np.array([1, 2]), "y": np.array([3, 4]),
              "t": np.array([100, 200]), "p": np.array([1, 0])}
    dataset = H5SplitEventDataset(fields)
    original = h5_source.validate_h5_event_fields
    calls = []
    def validate(values):
        calls.append(values)
        original(values)
    monkeypatch.setattr(h5_source, "validate_h5_event_fields", validate)
    monkeypatch.setattr(h5_replay, "validate_h5_event_fields", validate)
    batches = list(h5_replay._event_batches(dataset, 0, 5000, "t", "p", lambda: True))
    assert len(calls) == 1
    assert batches[0].tolist() == [(1, 3, 1, 100), (2, 4, 0, 200)]


def test_standard_h5_batch_is_validated_without_copy():
    from backend.h5_replay import h5_events_to_event_cd
    events = np.zeros(3, dtype=EVENT_CD_DTYPE)
    events["t"] = [1, 2, 3]
    assert h5_events_to_event_cd(events, "t", "p") is events
    events["p"][0] = 9
    with pytest.raises(ValueError, match="invalid"):
        h5_events_to_event_cd(events, "t", "p")
