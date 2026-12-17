import queue

import numpy as np
import pytest

from backend.event_processing import (
    EVENT_CD_DTYPE,
    build_inference_payload,
    downsample_crop_normalize_events,
    downsample_normalize_events,
    downsample_roi_normalize_events,
    event_time_field,
    filter_events_by_roi,
    normalize_noise_filter_type,
    normalize_roi,
    put_latest,
    replace_oldest_nowait,
    to_event_cd,
)


def test_normalize_noise_filter_type_accepts_aliases():
    assert normalize_noise_filter_type("off") == "none"
    assert normalize_noise_filter_type("Activity Noise") == "activity"
    assert normalize_noise_filter_type("spatio-temporal-contrast") == "stc"
    assert normalize_noise_filter_type("unknown") == "none"


@pytest.mark.parametrize(
    ("roi", "expected"),
    [
        ((-10, 20, 50, 100), (0, 20, 40, 100)),
        ((620, 20, 50, 100), (620, 20, 20, 100)),
        ((10, -20, 50, 100), (10, 0, 50, 80)),
        ((10, 450, 50, 100), (10, 450, 50, 30)),
    ],
)
def test_normalize_roi_intersects_partially_overlapping_sensor_edges(roi, expected):
    assert normalize_roi(roi, 640, 480) == expected


@pytest.mark.parametrize(
    "roi",
    [
        (-20, 10, 5, 5),
        (640, 10, 5, 5),
        (10, -20, 5, 5),
        (10, 480, 5, 5),
    ],
)
def test_normalize_roi_rejects_rectangles_fully_outside_each_sensor_edge(roi):
    assert normalize_roi(roi, 640, 480) is None


@pytest.mark.parametrize(
    ("roi", "sensor_size"),
    [
        ((10, 10, 10, 10), (0, 480)),
        ((10, 10, 10, 10), (640, 0)),
        ((10, 10, 10, 10), (-1, 480)),
        ((10, 10, 10, 10), (640, -1)),
        ((10, 10, 0, 10), (640, 480)),
        ((10, 10, 10, 0), (640, 480)),
        ((10, 10, -1, 10), (640, 480)),
        ((10, 10, 10, -1), (640, 480)),
    ],
)
def test_normalize_roi_rejects_non_positive_sensor_or_roi_dimensions(roi, sensor_size):
    assert normalize_roi(roi, *sensor_size) is None


def test_normalize_roi_rejects_missing_roi():
    assert normalize_roi(None, 640, 480) is None


def test_filter_events_by_roi_keeps_only_inside_events():
    events = np.array(
        [(5, 5, 1, 100), (12, 12, 0, 110), (20, 20, 1, 120)],
        dtype=EVENT_CD_DTYPE,
    )

    filtered = filter_events_by_roi(events, (10, 10, 8, 8))

    assert filtered.tolist() == [(12, 12, 0, 110)]


def test_to_event_cd_accepts_common_field_names():
    source = np.array(
        [(1, 2, 123, 1)],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )

    converted = to_event_cd(source)

    assert converted.dtype == EVENT_CD_DTYPE
    assert converted.tolist() == [(1, 2, 1, 123)]
    assert event_time_field(source) == "timestamp"


def test_to_event_cd_rejects_missing_fields():
    source = np.array([(1, 2)], dtype=[("x", "<u2"), ("y", "<u2")])

    with pytest.raises(ValueError):
        to_event_cd(source)


def test_downsample_roi_normalize_events_returns_roi_relative_values():
    data = np.array(
        [
            [10, 20, 1000],
            [20, 30, 2000],
            [90, 90, 3000],
        ],
        dtype=np.float32,
    )

    x_norm, y_norm, t_norm = downsample_roi_normalize_events(data, (10, 20, 20, 20))

    assert np.allclose(x_norm, [0.0, 0.5])
    assert np.allclose(y_norm, [0.0, 0.5])
    assert len(t_norm) == 2
    assert t_norm[0] == pytest.approx(0.0)


def test_put_latest_preserves_config_when_queue_is_full():
    target = queue.Queue(maxsize=1)
    target.put_nowait({"msg_type": "CONFIG"})

    put_latest(target, {"msg_type": "EVENTS"})

    assert target.get_nowait() == {"msg_type": "CONFIG"}


def test_replace_oldest_nowait_puts_when_queue_has_space():
    target = queue.Queue(maxsize=2)

    assert replace_oldest_nowait(target, "new")
    assert target.get_nowait() == "new"


def test_replace_oldest_nowait_replaces_oldest_when_full():
    target = queue.Queue(maxsize=1)
    target.put_nowait("old")

    assert replace_oldest_nowait(target, "new")
    assert target.get_nowait() == "new"


def test_replace_oldest_nowait_handles_missing_queue():
    assert replace_oldest_nowait(None, "new") is False


def test_retry_if_consumer_empties_full_queue():
    class DrainedQueue(queue.Queue):
        def put_nowait(self, item):
            if self.full():
                self.get_nowait()
                raise queue.Full
            super().put_nowait(item)

    target = DrainedQueue(1)
    target.put("old")
    assert replace_oldest_nowait(target, "new")
    assert target.get_nowait() == "new"


def test_atomic_queue_retains_controls_and_accounts_for_eviction():
    from backend.event_processing import LatestQueue
    from backend.inference_worker_control import INFERENCE_STOP_SIGNAL

    for control in ({"msg_type": "CONFIG"}, INFERENCE_STOP_SIGNAL):
        target = LatestQueue(2)
        for value in range(3):
            assert put_latest(target, value)
        assert target.get_nowait() == 1
        target.task_done()
        target.put_nowait(control)
        assert not put_latest(target, 3)
        assert target.get_nowait() == 2
        target.task_done()
        assert target.get_nowait() is control
        target.task_done()
        assert target.unfinished_tasks == 0
        assert target.empty()


@pytest.mark.parametrize("mode", ["crop", "roi", "full"])
@pytest.mark.parametrize("constant_time", [True, False])
def test_early_sampling_matches_full_window_normalization(mode, constant_time):
    events = np.zeros(8192, dtype=EVENT_CD_DTYPE)
    rows = np.arange(len(events))
    events["x"] = rows % 320
    events["y"] = rows % 240
    events["t"] = 2**43 + (0 if constant_time else rows)
    roi = (30, 10, 200, 120) if mode == "roi" else None
    matrix = np.column_stack((events["x"], events["y"], events["t"]))
    if roi:
        x, y, t = downsample_roi_normalize_events(matrix, roi)
    elif mode == "full":
        x, y, t = downsample_normalize_events(matrix, 320, 240)
    else:
        x, y, t = downsample_crop_normalize_events(matrix, 320, 240)
    indices = np.sort(np.random.default_rng(42).choice(len(x), 1024, replace=False))
    expected = np.column_stack((t, x, y))[indices].astype(np.float32)
    payload = build_inference_payload(
        events, 320, 240, roi, mode, rng=np.random.default_rng(42)
    )
    np.testing.assert_array_equal(payload["data"], expected)
    assert payload["timestamp"] == events["t"][-1]
    assert payload["cropped"] == (mode != "full")


@pytest.mark.parametrize("width", [320, 640, 1280, 346])
def test_sampled_crop_matches_scaled_boundary_columns(width):
    left = int(np.ceil(96 * width / 640))
    right = int(np.ceil(608 * width / 640))
    events = np.zeros(4096, dtype=EVENT_CD_DTYPE)
    events["x"] = np.tile([left - 1, left, right - 1, right], 1024)
    events["t"] = np.arange(len(events))
    x, y, t = downsample_crop_normalize_events(
        np.column_stack((events["x"], events["y"], events["t"])), width, 480,
    )
    indices = np.sort(np.random.default_rng(17).choice(len(x), 1024, replace=False))
    expected = np.column_stack((t, x, y))[indices].astype(np.float32)
    result = build_inference_payload(events, width, 480, rng=np.random.default_rng(17))
    np.testing.assert_array_equal(result["data"], expected)


def test_early_sampling_preserves_exact_crop_capacity():
    events = np.zeros(1026, dtype=EVENT_CD_DTYPE)
    events["x"] = 96
    events["x"][:2] = [95, 608]
    assert build_inference_payload(events, 640, 480)["data"].shape == (1024, 3)
    assert build_inference_payload(events[:-1], 640, 480) is None


def test_atomic_discard_preserves_controls_and_task_accounting():
    from backend.event_processing import LatestQueue
    from backend.inference_worker_control import INFERENCE_STOP_SIGNAL

    target = LatestQueue(3)
    for item in (1, 2, INFERENCE_STOP_SIGNAL):
        target.put_nowait(item)
    target.discard_except(lambda item: item is INFERENCE_STOP_SIGNAL)
    assert target.unfinished_tasks == 1
    assert not target.publish(3)
    assert target.get_nowait() is INFERENCE_STOP_SIGNAL
    target.task_done()
    assert target.unfinished_tasks == 0


def test_build_inference_payload_returns_none_when_too_few_points():
    events = np.array([(10, 10, 1, 100)], dtype=EVENT_CD_DTYPE)

    payload = build_inference_payload(events, width=640, height=480, target_points=2)

    assert payload is None


def test_build_inference_payload_uses_roi_relative_coordinates():
    events = np.array(
        [(10, 20, 1, 100), (20, 30, 1, 200)],
        dtype=EVENT_CD_DTYPE,
    )

    payload = build_inference_payload(
        events,
        width=640,
        height=480,
        roi=(10, 20, 20, 20),
        target_points=2,
    )

    assert payload["msg_type"] == "EVENTS"
    assert payload["cropped"] is True
    assert payload["timestamp"] == 200
    assert payload["data"].shape == (2, 3)
    assert np.allclose(payload["data"][:, 1], [0.0, 0.5])
    assert np.allclose(payload["data"][:, 2], [0.0, 0.5])


def test_build_inference_payload_can_use_full_frame_normalization():
    events = np.array(
        [(0, 0, 1, 100), (320, 240, 1, 200)],
        dtype=EVENT_CD_DTYPE,
    )

    payload = build_inference_payload(
        events,
        width=640,
        height=480,
        fallback_normalization="full",
        target_points=2,
    )

    assert payload["cropped"] is False
    assert np.allclose(payload["data"][:, 1], [0.0, 0.5])
    assert np.allclose(payload["data"][:, 2], [0.0, 0.5])
