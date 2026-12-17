from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

import backend.recording as recording_module
from backend.recording import RawRecorder


@pytest.fixture(autouse=True)
def record_in_temporary_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(recording_module, "__file__", str(tmp_path / "project/backend/recording.py"))


class FakeEventsStream:
    def __init__(self):
        self.started_path = None
        self.stop_count = 0

    def log_raw_data(self, path):
        self.started_path = path
        return True

    def stop_log_raw_data(self):
        self.stop_count += 1


class FakeDevice:
    def __init__(self, stream):
        self.stream = stream

    def get_i_events_stream(self):
        return self.stream


def test_raw_recorder_starts_with_timestamped_filename(tmp_path):
    stream = FakeEventsStream()
    recorder = RawRecorder(clock=lambda _: "20260623_120000")

    started = recorder.start(FakeDevice(stream))

    assert started
    assert recorder.is_recording
    assert Path(stream.started_path) == tmp_path / "project/record/recording_20260623_120000.raw"
    assert recorder.last_path == Path(stream.started_path)


def test_frozen_raw_recorder_uses_writable_user_directory(tmp_path, monkeypatch):
    stream = FakeEventsStream()
    monkeypatch.setattr(recording_module.sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    recorder = RawRecorder(clock=lambda _: "20260623_120000")

    assert recorder.start(FakeDevice(stream))

    expected_path = (
        tmp_path
        / "LocalAppData"
        / "UI_Event"
        / "record"
        / "recording_20260623_120000.raw"
    )
    assert Path(stream.started_path) == expected_path
    assert expected_path.parent.is_dir()


def test_recording_status_reports_actual_unique_path_once(tmp_path):
    from backend.playback_coordinator import PlaybackCoordinator

    stream = FakeEventsStream()
    messages = []
    recorder = RawRecorder(clock=lambda _: "20260623_120000", output_dir=tmp_path)
    coordinator = PlaybackCoordinator(recorder=recorder, status_callback=messages.append)
    coordinator.device = FakeDevice(stream)
    for suffix in ("", "_001"):
        assert coordinator.start_recording()
        assert coordinator.stop_recording()
        expected = tmp_path / f"recording_20260623_120000{suffix}.raw"
        assert messages[-1] == f"录制已保存：{expected}"
    coordinator.stop_recording()
    assert len(messages) == 2


def test_raw_recorder_stops_stream():
    stream = FakeEventsStream()
    recorder = RawRecorder(clock=lambda _: "20260623_120000")
    recorder.start(FakeDevice(stream))

    stopped = recorder.stop(FakeDevice(stream))

    assert stopped
    assert not recorder.is_recording
    assert stream.stop_count == 1


def test_raw_recorder_handles_missing_device_or_stream():
    recorder = RawRecorder(clock=lambda _: "20260623_120000")

    assert not recorder.start(None)
    assert not recorder.is_recording
    assert not recorder.stop(FakeDevice(None))
    assert not recorder.is_recording


def test_fast_recording_restart_and_new_recorder_preserve_previous_files(tmp_path):
    paths = []
    def write(path):
        paths.append(Path(path))
        Path(path).write_bytes(f"record {len(paths)}".encode())
        return True
    stream = SimpleNamespace(log_raw_data=write, stop_log_raw_data=lambda: None)
    device = FakeDevice(stream)
    for _ in range(2):
        recorder = RawRecorder(clock=lambda _: "20261003_120000", output_dir=tmp_path)
        assert recorder.start(device)
        assert recorder.stop(device)
        assert recorder.start(device)
        assert recorder.stop(device)
    assert len(set(paths)) == 4
    assert [path.read_bytes() for path in paths] == [b"record 1", b"record 2", b"record 3", b"record 4"]


def test_concurrent_recorders_reserve_distinct_paths(tmp_path):
    def record(index):
        paths = []
        def write(path):
            paths.append(Path(path))
            Path(path).write_text(str(index))
            return True
        recorder = RawRecorder(clock=lambda _: "20261003_120000", output_dir=tmp_path)
        assert recorder.start(FakeDevice(SimpleNamespace(log_raw_data=write)))
        return paths[0]
    with ThreadPoolExecutor(max_workers=4) as executor:
        paths = list(executor.map(record, range(12)))
    assert len(set(paths)) == 12
    assert [path.read_text() for path in paths] == [str(index) for index in range(12)]


@pytest.mark.parametrize("raises", [False, True])
def test_failed_recording_cleans_reservation_without_removing_existing_file(tmp_path, raises):
    existing = tmp_path / "recording_20261003_120000.raw"
    existing.write_bytes(b"keep existing recording")
    def fail(path):
        if raises:
            raise RuntimeError("SDK start failed")
        return False
    recorder = RawRecorder(clock=lambda _: "20261003_120000", output_dir=tmp_path)
    if raises:
        with pytest.raises(RuntimeError, match="SDK start failed"):
            recorder.start(FakeDevice(SimpleNamespace(log_raw_data=fail)))
    else:
        assert not recorder.start(FakeDevice(SimpleNamespace(log_raw_data=fail)))
    assert not recorder.is_recording
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"keep existing recording"
