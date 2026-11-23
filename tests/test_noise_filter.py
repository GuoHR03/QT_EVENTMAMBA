import numpy as np
import pytest

from backend.event_processing import EVENT_CD_DTYPE
from backend.noise_filter import NoiseFilterPipeline


class FakeOutput:
    def __init__(self):
        self.value = np.array([(2, 3, 1, 200)], dtype=EVENT_CD_DTYPE)

    def numpy(self, copy=False):
        if copy:
            return self.value.copy()
        return self.value


class FakeAlgorithm:
    def __init__(self):
        self.output = FakeOutput()
        self.received = None

    def get_empty_output_buffer(self):
        return self.output

    def process_events(self, events, output):
        self.received = events.copy()


def test_disabled_noise_filter_reports_and_passes_events_through():
    messages = []
    pipeline = NoiseFilterPipeline("none", status_callback=messages.append)
    events = np.array([(1, 2, 1, 100)], dtype=EVENT_CD_DTYPE)

    pipeline.initialize(640, 480)
    result = pipeline.apply(events)

    assert messages == ["[NoiseFilter] Disabled"]
    assert result is events
    assert not pipeline.enabled


def test_disabled_noise_filter_can_suppress_initial_status():
    messages = []
    pipeline = NoiseFilterPipeline("none", status_callback=messages.append, report_initial_status=False)

    pipeline.initialize(640, 480)

    assert messages == []


def test_noise_filter_apply_converts_common_event_fields():
    pipeline = NoiseFilterPipeline("activity")
    algorithm = FakeAlgorithm()
    pipeline.algorithm = algorithm
    pipeline.output = algorithm.get_empty_output_buffer()
    events = np.array(
        [(1, 2, 100, 1)],
        dtype=[("x", "<u2"), ("y", "<u2"), ("timestamp", "<i8"), ("polarity", "i1")],
    )

    result = pipeline.apply(events)

    assert algorithm.received.dtype == EVENT_CD_DTYPE
    assert algorithm.received.tolist() == [(1, 2, 1, 100)]
    assert result.tolist() == [(2, 3, 1, 200)]


def test_noise_filter_failure_reports_once_and_returns_raw_events():
    messages = []
    pipeline = NoiseFilterPipeline("activity", status_callback=messages.append)
    pipeline.algorithm = object()
    pipeline.output = FakeOutput()
    events = np.array([(1, 2, 1, 100)], dtype=EVENT_CD_DTYPE)

    assert pipeline.apply(events) is events
    assert pipeline.apply(events) is events

    assert len(messages) == 1
    assert messages[0].startswith("[NoiseFilter] Filtering failed")


def test_noise_filter_settings_hot_update_rebuilds_and_disables(monkeypatch):
    messages = []
    pipeline = NoiseFilterPipeline("none", status_callback=messages.append)
    algorithms = []

    def create_algorithm(width, height):
        algorithm = FakeAlgorithm()
        algorithms.append(algorithm)
        return algorithm

    monkeypatch.setattr("backend.noise_filter._METAVISION_CV_IMPORT_ERROR", None)
    monkeypatch.setattr(pipeline, "_create_algorithm", create_algorithm)
    pipeline.initialize(640, 480)

    assert pipeline.update_settings("activity", 5000)
    assert pipeline.enabled
    assert pipeline.filter_type == "activity"
    assert pipeline.threshold_us == 5000

    message_count = len(messages)
    pipeline.reset()
    assert len(algorithms) == 2
    assert len(messages) == message_count

    assert pipeline.update_settings("none", 5000)
    assert not pipeline.enabled
    assert messages[-1] == "[NoiseFilter] Disabled"


@pytest.mark.parametrize("stage", ["constructor", "output"])
def test_initialization_failure_allows_same_parameter_retry(monkeypatch, stage):
    pipeline = NoiseFilterPipeline("trail", 20000)
    calls = []
    def create(width, height):
        calls.append(True)
        algorithm = FakeAlgorithm()
        if len(calls) == 1:
            if stage == "constructor":
                raise RuntimeError("temporary SDK failure")
            def fail_output():
                raise RuntimeError("temporary output failure")
            algorithm.get_empty_output_buffer = fail_output
        return algorithm
    monkeypatch.setattr("backend.noise_filter._METAVISION_CV_IMPORT_ERROR", None)
    monkeypatch.setattr(pipeline, "_create_algorithm", create)
    pipeline.initialize(320, 240)
    assert not pipeline.enabled
    assert pipeline.needs_retry
    assert pipeline.update_settings("trail", 20000)
    assert len(calls) == 2
    assert pipeline.enabled
    assert pipeline.last_error is None
    assert not pipeline.needs_retry
    assert not pipeline.update_settings("trail", 20000)


def test_hot_update_and_reset_failures_retain_working_filter(monkeypatch):
    pipeline = NoiseFilterPipeline("activity", 10000)
    algorithm = FakeAlgorithm()
    monkeypatch.setattr("backend.noise_filter._METAVISION_CV_IMPORT_ERROR", None)
    monkeypatch.setattr(pipeline, "_create_algorithm", lambda width, height: algorithm)
    pipeline.initialize(320, 240)
    previous = pipeline.snapshot_state()
    def fail(width, height):
        raise RuntimeError("construction failed")
    monkeypatch.setattr(pipeline, "_create_algorithm", fail)
    with pytest.raises(RuntimeError, match="construction failed"):
        pipeline.update_settings("trail", 20000)
    assert pipeline.snapshot_state() == previous
    with pytest.raises(RuntimeError, match="construction failed"):
        pipeline.reset()
    assert pipeline.snapshot_state() == previous
    assert pipeline.enabled
