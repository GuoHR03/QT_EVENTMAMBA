import queue
import threading
from types import SimpleNamespace

import pytest

from backend.event_source import SourceMetadata
from backend.playback_config import PlaybackConfig, PlaybackConfigController
from backend.playback_coordinator import PlaybackCoordinator, _discard_queue_items
from backend.renderer_factory import MetavisionFrameRenderer
from backend.event_frame_renderer import EventFrameRenderer
from backend.noise_filter import NoiseFilterPipeline
from app.controller import AppController
from app.settings import AppSettings


def test_only_independently_owned_frames_bypass_the_qt_copy():
    frames = []
    coordinator = PlaybackCoordinator(frame_callback=lambda frame, ts: frames.append(frame))
    buffer = [1, 2, 3]
    coordinator.renderer = FakeRenderer()
    coordinator._on_source_frame(1, buffer)
    buffer[0] = 4
    assert frames[0] == [1, 2, 3]

    coordinator.renderer = EventFrameRenderer(3, 1)
    coordinator._on_source_frame(2, buffer)
    assert frames[1] is buffer


class FakeRenderer:
    def __init__(self):
        self.settings = []
        self.reset_count = 0

    def set_display_settings(self, palette, fps):
        self.settings.append((palette, fps))

    def reset(self):
        self.reset_count += 1
        return True


class FakeSource:
    def __init__(self, frame_callback):
        self.renderer = FakeRenderer()
        self.device = object()
        self.seek_time_us = 300
        self.frame_callback = frame_callback
        self.close_count = 0
        self.request_stop_count = 0
        self.run_count = 0

    def metadata(self):
        return SourceMetadata(
            source_type="metavision",
            width=320,
            height=240,
            start_time_us=100,
            end_time_us=1100,
            seekable=True,
        )

    def run(self, context, event_pipeline):
        self.run_count += 1
        self.frame_callback(550, [1, 2, 3])
        context.progress_callback(600)

    def request_stop(self):
        self.request_stop_count += 1

    def close(self):
        self.close_count += 1


class FakeNoiseFilter:
    def __init__(self, filter_type, threshold_us, **kwargs):
        self.created_with = (filter_type, threshold_us, kwargs)
        self.initialized = []
        self.updates = []
        self.reset_count = 0

    def initialize(self, width, height):
        self.initialized.append((width, height))

    def update_settings(self, filter_type, threshold_us):
        self.updates.append((filter_type, threshold_us))

    def reset(self):
        self.reset_count += 1

    def apply(self, events):
        return events


class FakeWorker:
    def __init__(self):
        self.start_count = 0
        self.stop_modes = []
        self.wait_count = 0

    def start(self):
        self.start_count += 1

    def stop(self, discard_pending=True):
        self.stop_modes.append(discard_pending)

    def wait(self, timeout_ms=None):
        self.wait_count += 1


class FakeRecorder:
    def __init__(self):
        self.is_recording = False
        self.started_devices = []
        self.stopped_devices = []

    def start(self, device):
        self.started_devices.append(device)
        self.is_recording = device is not None
        return self.is_recording

    def stop(self, device):
        self.stopped_devices.append(device)
        self.is_recording = False
        return device is not None


def test_coordinator_assembles_playback_and_reports_frames_and_progress():
    config_controller = PlaybackConfigController(
        PlaybackConfig(roi=(10, 20, 100, 80), nn_interval_ms=20)
    )
    source_calls = []
    worker_calls = []
    frames = []
    progress = []
    source_sizes = []
    worker = FakeWorker()
    recorder = FakeRecorder()

    def source_factory(**kwargs):
        source_calls.append(kwargs)
        return FakeSource(kwargs["frame_callback"])

    def worker_factory(*args, **kwargs):
        worker_calls.append((args, kwargs))
        return worker

    coordinator = PlaybackCoordinator(
        config_controller=config_controller,
        target_queue="target",
        input_path="events.raw",
        seek_fraction=0.25,
        duration_hint_us=1000,
        frame_callback=lambda frame, timestamp: frames.append((frame, timestamp)),
        progress_callback=lambda current, total: progress.append((current, total)),
        source_ready_callback=lambda width, height: source_sizes.append((width, height)),
        source_factory=source_factory,
        inference_worker_factory=worker_factory,
        noise_filter_factory=FakeNoiseFilter,
        recorder=recorder,
    )

    coordinator.run()

    assert len(source_calls) == 1
    assert source_calls[0]["input_path"] == "events.raw"
    assert source_calls[0]["seek_fraction"] == 0.25
    assert source_calls[0]["duration_hint_us"] == 1000
    assert source_calls[0]["hardware_roi"] == (10, 20, 100, 80)
    assert frames == [([1, 2, 3], 550)]
    assert progress == [(200, 1000), (500, 1000)]
    assert source_sizes == [(320, 240)]
    assert coordinator.width == 320
    assert coordinator.height == 240
    assert coordinator.source_type == "metavision"
    assert coordinator.noise_filter.initialized == [(320, 240)]
    assert coordinator.source.close_count == 1
    assert not coordinator.is_running

    worker_args, worker_kwargs = worker_calls[0]
    assert worker_args[1:4] == (320, 240, "target")
    assert callable(worker_args[4])
    assert worker_kwargs["roi_getter"]() == (10, 20, 100, 80)
    assert worker.start_count == 1
    assert worker.stop_modes == [False]
    assert worker.wait_count == 1

    assert coordinator.start_recording()
    assert coordinator.is_recording
    assert recorder.started_devices == [coordinator.device]
    assert coordinator.stop_recording()
    assert not coordinator.is_recording
    assert recorder.stopped_devices == [coordinator.device]


def test_coordinator_applies_runtime_display_noise_and_roi_updates():
    controller = PlaybackConfigController(PlaybackConfig())
    source = None

    def source_factory(**kwargs):
        nonlocal source
        source = FakeSource(kwargs["frame_callback"])
        return source

    coordinator = PlaybackCoordinator(
        config_controller=controller,
        source_factory=source_factory,
        inference_worker_factory=lambda *args, **kwargs: FakeWorker(),
        noise_filter_factory=FakeNoiseFilter,
    )
    coordinator.run()

    updated = PlaybackConfig(
        palette="Light",
        fps=60,
        replay_factor=2.0,
        roi=(5, 6, 70, 80),
        noise_filter_type="trail",
        noise_filter_threshold_us=2500,
    )
    previous = coordinator.update_config(updated)

    assert previous == PlaybackConfig()
    assert controller.get() == updated
    assert source.renderer.settings == [("Light", 60.0)]
    assert source.renderer.reset_count == 1
    assert coordinator.noise_filter.updates == [("trail", 2500)]
    assert coordinator.roi_tuple() == (5, 6, 70, 80)

    coordinator.update_config(updated.with_updates(roi=None))
    assert coordinator.noise_filter.reset_count == 1
    assert source.renderer.reset_count == 2


def test_coordinator_stopped_before_run_does_not_open_source():
    source_calls = []
    coordinator = PlaybackCoordinator(
        source_factory=lambda **kwargs: source_calls.append(kwargs),
        inference_worker_factory=lambda *args, **kwargs: FakeWorker(),
        noise_filter_factory=FakeNoiseFilter,
    )

    coordinator.stop()
    coordinator.run()

    assert source_calls == []
    assert not coordinator.is_running


def test_roi_update_discards_stale_queues_and_rejects_old_publisher():
    target_queue = queue.Queue(maxsize=3)
    target_queue.put_nowait({"msg_type": "EVENTS", "timestamp": 1})
    target_queue.put_nowait({"msg_type": "CONFIG", "width": 640})
    coordinator = PlaybackCoordinator(
        target_queue=target_queue,
        noise_filter_factory=FakeNoiseFilter,
    )
    coordinator.inference_queue.put_nowait("old-window")
    old_generation, _ = coordinator.roi_snapshot()

    coordinator.update_config(PlaybackConfig(roi=(10, 20, 30, 40)))

    assert coordinator.inference_queue.empty()
    assert target_queue.get_nowait()["msg_type"] == "CONFIG"
    assert target_queue.empty()
    assert not coordinator._publish_inference_payload(
        {"msg_type": "EVENTS"},
        old_generation,
    )
    assert target_queue.empty()


def test_analysis_gate_discards_queued_data_and_rejects_inflight_after_reenable():
    target_queue = queue.Queue(maxsize=4)
    target_queue.put_nowait({"msg_type": "CONFIG", "width": 640})
    target_queue.put_nowait({"msg_type": "EVENTS", "timestamp": 1})
    coordinator = PlaybackCoordinator(
        target_queue=target_queue,
        analysis_enabled=True,
        noise_filter_factory=FakeNoiseFilter,
    )
    coordinator.inference_queue.put_nowait("old-window")
    old_generation, _roi = coordinator.roi_snapshot()

    assert coordinator.set_analysis_enabled(False)
    assert coordinator.inference_queue.empty()
    assert target_queue.get_nowait()["msg_type"] == "CONFIG"
    assert target_queue.empty()

    assert coordinator.set_analysis_enabled(True)
    assert not coordinator._publish_inference_payload(
        {"msg_type": "EVENTS", "timestamp": 2},
        old_generation,
    )
    assert target_queue.empty()

    current_generation, _roi = coordinator.roi_snapshot()
    assert coordinator._publish_inference_payload(
        {"msg_type": "EVENTS", "timestamp": 3},
        current_generation,
    )
    assert target_queue.get_nowait()["timestamp"] == 3


class _RefillingQueue:
    """Queue double that refills itself between draining and reinsertion."""

    def __init__(self):
        self.items = [{"msg_type": "CONFIG"}, {"msg_type": "EVENTS", "timestamp": 1}]
        self.reject_puts = 1

    def get_nowait(self):
        if not self.items:
            raise queue.Empty
        return self.items.pop(0)

    def put_nowait(self, item):
        if self.reject_puts:
            self.reject_puts -= 1
            self.items.append({"msg_type": "EVENTS", "timestamp": 99})
            raise queue.Full
        self.items.append(item)


def test_discard_queue_items_keeps_control_message_when_queue_refills():
    target_queue = _RefillingQueue()

    _discard_queue_items(
        target_queue,
        preserve=lambda item: isinstance(item, dict) and item.get("msg_type") == "CONFIG",
    )

    assert target_queue.items == [{"msg_type": "CONFIG"}]


@pytest.mark.parametrize("stage", ["display", "roi_reset", "noise_constructor", "noise_output"])
def test_combined_update_restores_actual_components_on_each_failure_then_retries(monkeypatch, stage):
    factories = []
    fail_enabled = [True]
    def factory(width, height, fps, palette, callback):
        factories.append((fps, palette))
        should_fail = (stage == "display" and len(factories) == 2) or (stage == "roi_reset" and len(factories) == 3)
        if fail_enabled[0] and should_fail:
            fail_enabled[0] = False
            raise RuntimeError("renderer creation failed")
        return SimpleNamespace(process_events=lambda events: None)
    renderer = MetavisionFrameRenderer(320, 240, 30, "Dark", None, factory)
    coordinator = PlaybackCoordinator()
    coordinator.renderer = renderer
    monkeypatch.setattr("backend.noise_filter._METAVISION_CV_IMPORT_ERROR", None)
    coordinator.noise_filter.initialize(320, 240)
    def noise_factory(width, height):
        if fail_enabled[0] and stage == "noise_constructor":
            fail_enabled[0] = False
            raise RuntimeError("noise creation failed")
        def output():
            if fail_enabled[0] and stage == "noise_output":
                fail_enabled[0] = False
                raise RuntimeError("output creation failed")
            return object()
        return SimpleNamespace(get_empty_output_buffer=output)
    monkeypatch.setattr(coordinator.noise_filter, "_create_algorithm", noise_factory)
    backend = SimpleNamespace(set_prediction_mode=lambda mode: None, update_playback_config=coordinator.update_config,
        current_playback_config=coordinator.config_controller.get)
    controller = AppController(AppSettings(), backend)
    old_renderer = renderer.snapshot_state()
    old_noise = coordinator.noise_filter.snapshot_state()
    generation = coordinator.roi_snapshot()[0]
    controller.sync_capture_settings("Light", 60)
    with pytest.raises(RuntimeError, match="creation failed"):
        controller.apply_settings((10, 20, 100, 80), "center", "trail", 20000)
    assert renderer.snapshot_state() == old_renderer
    assert coordinator.noise_filter.snapshot_state() == old_noise
    assert controller.settings.playback_config == coordinator.config_controller.get() == PlaybackConfig()
    assert coordinator.roi_snapshot()[0] == generation
    controller.sync_capture_settings("Light", 60)
    assert controller.apply_settings((10, 20, 100, 80), "center", "trail", 20000)
    assert (renderer.palette_type, renderer.fps) == ("Light", 60)
    assert coordinator.noise_filter.enabled
    assert coordinator.config_controller.get() == controller.settings.playback_config
    assert coordinator.roi_snapshot()[0] == generation + 1


def test_aedat_renderer_colors_are_restored_when_noise_update_fails(monkeypatch):
    renderer = EventFrameRenderer(320, 240, "Dark")
    previous = renderer.snapshot_state()
    coordinator = PlaybackCoordinator()
    coordinator.renderer = renderer
    monkeypatch.setattr("backend.noise_filter._METAVISION_CV_IMPORT_ERROR", None)
    coordinator.noise_filter.initialize(320, 240)
    def fail(width, height):
        raise RuntimeError("SDK unavailable")
    monkeypatch.setattr(coordinator.noise_filter, "_create_algorithm", fail)
    with pytest.raises(RuntimeError, match="SDK unavailable"):
        coordinator.update_config(PlaybackConfig(palette="Light", noise_filter_type="trail"))
    assert renderer.palette_type == "Dark"
    assert renderer.background is previous[1]
    assert renderer.positive is previous[2]
    assert renderer.negative is previous[3]


def test_same_settings_submission_retries_filter_that_failed_on_startup(monkeypatch):
    config = PlaybackConfig(noise_filter_type="trail", noise_filter_threshold_us=20000)
    coordinator = PlaybackCoordinator(config_controller=PlaybackConfigController(config))
    monkeypatch.setattr("backend.noise_filter._METAVISION_CV_IMPORT_ERROR", None)
    attempts = []
    def construct(width, height):
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("startup allocation failed")
        return SimpleNamespace(get_empty_output_buffer=lambda: object())
    monkeypatch.setattr(coordinator.noise_filter, "_create_algorithm", construct)
    coordinator.noise_filter.initialize(320, 240)
    assert coordinator.noise_filter.needs_retry
    backend = SimpleNamespace(set_prediction_mode=lambda mode: None, update_playback_config=coordinator.update_config)
    controller = AppController(AppSettings(playback_config=config), backend)
    assert not controller.apply_settings(None, "center", "trail", 20000)
    assert coordinator.noise_filter.enabled
    assert coordinator.noise_filter.last_error is None
    assert len(attempts) == 2


def test_failed_multi_step_update_does_not_expose_intermediate_generator():
    entered, resume, observer_started, observed = (threading.Event() for _ in range(4))
    calls = []
    def factory(*args):
        calls.append(True)
        if len(calls) == 3:
            entered.set()
            assert resume.wait(2)
            raise RuntimeError("reset failed")
        return object()
    renderer = MetavisionFrameRenderer(320, 240, 30, "Dark", None, factory)
    coordinator = PlaybackCoordinator()
    coordinator.renderer = renderer
    previous = renderer.snapshot_state()
    errors, seen = [], []
    def update():
        try:
            coordinator.update_config(PlaybackConfig(palette="Light", roi=(10, 20, 30, 40)))
        except Exception as exc:
            errors.append(str(exc))
    def observe():
        observer_started.set()
        seen.append(renderer.snapshot_state())
        observed.set()
    updater = threading.Thread(target=update)
    observer = threading.Thread(target=observe)
    updater.start()
    try:
        assert entered.wait(2)
        observer.start()
        assert observer_started.wait(2)
        assert not observed.wait(.05)
    finally:
        resume.set()
        updater.join(2)
        if observer.ident is not None:
            observer.join(2)
    assert not updater.is_alive() and not observer.is_alive()
    assert errors == ["reset failed"]
    assert seen == [previous]


def test_payload_publisher_reports_config_backpressure():
    from backend.event_processing import LatestQueue

    target = LatestQueue(1)
    coordinator = PlaybackCoordinator(target_queue=target, analysis_enabled=True)
    config = {"msg_type": "CONFIG"}
    target.put_nowait(config)
    assert not coordinator._publish_inference_payload({"msg_type": "EVENTS"}, None)
    assert target.get_nowait() is config
    assert coordinator._publish_inference_payload({"msg_type": "EVENTS"}, None)
