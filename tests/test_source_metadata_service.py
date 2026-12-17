from threading import Thread as RealThread, Event
import json
import os
from pathlib import Path

import pytest

from backend.raw_metadata import raw_info_sidecar_path
from backend.source_metadata_service import SourceMetadataService


@pytest.fixture
def raw_path(tmp_path):
    path = tmp_path / "events.raw"
    path.write_bytes(b"original")
    return str(path)


class DeferredThread:
    def __init__(self, target, args, name, daemon):
        self.target = target
        self.args = args
        self.name = name
        self.daemon = daemon
        self.started = False

    def start(self):
        self.started = True

    def run(self):
        self.target(*self.args)


@pytest.fixture(autouse=True)
def deferred_workers(monkeypatch):
    monkeypatch.setattr("backend.source_metadata_service.threading.Thread", DeferredThread)


def resolve(service, path):
    service.ensure_duration_scan(path)
    if service._worker is not None:
        service._worker.run()


def test_metadata_service_uses_and_caches_raw_sidecar_duration(raw_path):
    calls = []
    service = SourceMetadataService(
        sidecar_reader=lambda path: calls.append(path) or 1234,
        duration_scanner=lambda _path: 9999,
    )

    resolve(service, raw_path)
    assert service.duration_hint(raw_path) == 1234
    assert service.duration_hint(raw_path) == 1234
    assert calls == [raw_path]
    assert not service.ensure_duration_scan(raw_path)


def test_metadata_service_scans_missing_raw_duration_once_and_notifies(raw_path):
    workers = []
    callbacks = []

    def worker_factory(**kwargs):
        worker = DeferredThread(**kwargs)
        workers.append(worker)
        return worker

    service = SourceMetadataService(
        sidecar_reader=lambda _path: 0,
        duration_scanner=lambda _path: 5678,
        worker_factory=worker_factory,
    )

    callback = lambda path, duration: callbacks.append((path, duration))
    assert service.ensure_duration_scan(raw_path, callback)
    assert not service.ensure_duration_scan(raw_path, callback)
    assert len(workers) == 1
    assert workers[0].started

    workers[0].run()

    assert callbacks == [(raw_path, 5678)]
    assert service.duration_hint(raw_path) == 5678


def test_metadata_service_does_not_scan_non_raw_files():
    sidecar_calls = []
    service = SourceMetadataService(
        sidecar_reader=lambda path: sidecar_calls.append(path) or 100,
    )

    assert service.duration_hint("events.h5") == 0
    assert not service.ensure_duration_scan("events.aedat4")
    assert sidecar_calls == []


def test_metadata_service_accepts_duration_reported_by_source(raw_path):
    service = SourceMetadataService(sidecar_reader=lambda _path: 0)

    assert service.record_duration(raw_path, 4321)
    assert service.duration_hint(raw_path) == 4321
    assert not service.record_duration(raw_path, 0)


@pytest.mark.parametrize("change", ["resize", "rewrite", "replace", "delete"])
def test_cache_invalidates_when_source_file_changes(raw_path, tmp_path, change):
    duration = [100]
    calls = []
    service = SourceMetadataService(sidecar_reader=lambda path: calls.append(path) or duration[0])
    resolve(service, raw_path)
    assert service.duration_hint(raw_path) == 100
    original = Path(raw_path).stat()
    duration[0] = 200
    if change == "resize":
        Path(raw_path).write_bytes(b"longer recording contents")
    elif change == "rewrite":
        Path(raw_path).write_bytes(b"modified")
        os.utime(raw_path, ns=(original.st_atime_ns, original.st_mtime_ns + 1000000000))
    elif change == "replace":
        replacement = tmp_path / "replacement.raw"
        replacement.write_bytes(b"modified")
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(raw_path)
    else:
        Path(raw_path).unlink()
    expected = 0 if change == "delete" else 200
    assert service.duration_hint(raw_path) == 0
    resolve(service, raw_path)
    assert service.duration_hint(raw_path) == expected
    assert len(calls) == (1 if change == "delete" else 2)
    if change == "delete":
        assert not service.record_duration(raw_path, 999)
        assert not service.ensure_duration_scan(raw_path)


def test_sidecar_change_invalidates_cached_duration(raw_path):
    sidecar = raw_info_sidecar_path(raw_path)
    sidecar.write_text(json.dumps({"duration": 100}), encoding="utf-8")
    service = SourceMetadataService()
    resolve(service, raw_path)
    assert service.duration_hint(raw_path) == 100
    previous = sidecar.stat()
    sidecar.write_text(json.dumps({"duration": 200}), encoding="utf-8")
    os.utime(sidecar, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1000000000))
    resolve(service, raw_path)
    assert service.duration_hint(raw_path) == 200


def test_replacement_file_supersedes_old_scan(raw_path):
    callbacks = []
    service = SourceMetadataService(sidecar_reader=lambda _: 0,
                                    duration_scanner=lambda _: 200)
    assert service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(("old", args)))
    worker = service._worker
    Path(raw_path).write_bytes(b"replacement file with different length")
    assert service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(("new", args)))
    assert service._worker is worker
    worker.run()
    assert service.duration_hint(raw_path) == 200
    assert callbacks == [("new", (raw_path, 200))]


def test_scan_can_create_sidecar_without_discarding_its_result(raw_path):
    workers, callbacks = [], []

    def factory(**kwargs):
        worker = DeferredThread(**kwargs)
        workers.append(worker)
        return worker

    def scan(path):
        raw_info_sidecar_path(path).write_text('{"duration": 321}', encoding="utf-8")
        return 321

    service = SourceMetadataService(duration_scanner=scan, worker_factory=factory)
    assert service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(args))
    workers[0].run()
    assert callbacks == [(raw_path, 321)]
    assert service.duration_hint(raw_path) == 321


def test_failed_worker_start_does_not_block_future_scan(raw_path):
    workers = []

    def factory(**kwargs):
        worker = DeferredThread(**kwargs)
        workers.append(worker)
        if len(workers) == 1:
            worker.start = lambda: (_ for _ in ()).throw(RuntimeError("thread start failed"))
        return worker

    service = SourceMetadataService(sidecar_reader=lambda _: 0, worker_factory=factory)
    assert not service.ensure_duration_scan(raw_path)
    assert service.ensure_duration_scan(raw_path)


def test_failed_scanner_releases_inflight_marker_for_retry(raw_path):
    workers = []

    def factory(**kwargs):
        worker = DeferredThread(**kwargs)
        workers.append(worker)
        return worker

    def fail(_path):
        raise RuntimeError("metadata read failed")

    service = SourceMetadataService(sidecar_reader=lambda _: 0,
                                    duration_scanner=fail, worker_factory=factory)
    assert service.ensure_duration_scan(raw_path)
    workers[0].run()
    assert service.ensure_duration_scan(raw_path)


def test_duration_hint_never_reads_sidecars(raw_path):
    calls = []
    service = SourceMetadataService(sidecar_reader=lambda p: calls.append(p) or 123)
    assert service.duration_hint(raw_path) == 0
    assert service.ensure_duration_scan(raw_path)
    assert calls == []
    service._worker.run()
    assert calls == [raw_path]
    assert service.duration_hint(raw_path) == 123


def test_sidecar_replaced_during_read_is_not_cached(raw_path):
    sidecar = raw_info_sidecar_path(raw_path)
    sidecar.write_text('{"duration": 100}', encoding="utf-8")
    callbacks = []
    def read(path):
        sidecar.write_text('{"duration": 20000}', encoding="utf-8")
        return 100
    service = SourceMetadataService(sidecar_reader=read)
    service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(args))
    service._worker.run()
    assert service.duration_hint(raw_path) == 0
    assert callbacks == []


def test_only_latest_pending_file_is_scanned(tmp_path):
    paths = []
    for i in range(20):
        p = tmp_path / f"{i}.raw"
        p.write_bytes(b"raw")
        paths.append(str(p))
    calls, callbacks = [], []
    service = SourceMetadataService(sidecar_reader=lambda p: calls.append(p) or 100)
    for path in paths:
        assert service.ensure_duration_scan(path, lambda *args: callbacks.append(args))
    service._worker.run()
    assert calls == [paths[-1]]
    assert callbacks == [(paths[-1], 100)]


def test_cancel_during_scanner_suppresses_result_and_runs_latest(raw_path, tmp_path):
    newer = str(tmp_path / "new.raw")
    Path(newer).write_bytes(b"new")
    calls, callbacks = [], []
    def scan(path):
        calls.append(path)
        if path == raw_path:
            service.ensure_duration_scan(newer, lambda *args: callbacks.append(args))
        return 200
    service = SourceMetadataService(sidecar_reader=lambda _: 0, duration_scanner=scan)
    service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(args))
    service._worker.run()
    assert calls == [raw_path, newer]
    assert callbacks == [(newer, 200)]
    assert service.duration_hint(raw_path) == 0


def test_close_during_scan_suppresses_callback_and_new_work(raw_path):
    callbacks = []
    def scan(path):
        service.close()
        return 500
    service = SourceMetadataService(sidecar_reader=lambda _: 0, duration_scanner=scan)
    service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(args))
    service._worker.run()
    assert callbacks == []
    assert service.duration_hint(raw_path) == 0
    assert not service.ensure_duration_scan(raw_path)


def test_cancel_allows_later_retry(raw_path):
    service = SourceMetadataService(sidecar_reader=lambda _: 123)
    service.ensure_duration_scan(raw_path)
    service.cancel_pending()
    service._worker.run()
    assert service.duration_hint(raw_path) == 0
    resolve(service, raw_path)
    assert service.duration_hint(raw_path) == 123


def test_duration_cache_evicts_least_recently_used(tmp_path):
    paths = [str(tmp_path / f"{i}.raw") for i in range(3)]
    for path in paths:
        Path(path).write_bytes(b"raw")
    service = SourceMetadataService(cache_capacity=2)
    service.record_duration(paths[0], 100)
    service.record_duration(paths[1], 200)
    assert service.duration_hint(paths[0]) == 100
    service.record_duration(paths[2], 300)
    assert service.duration_hint(paths[1]) == 0
    assert service.duration_hint(paths[0]) == 100
    assert service.duration_hint(paths[2]) == 300


def test_real_worker_serializes_scans_and_discards_cancelled_result(raw_path, tmp_path):
    newer = str(tmp_path / "new.raw")
    Path(newer).write_bytes(b"new")
    entered, release, finished = Event(), Event(), Event()
    calls, callbacks = [], []
    def scan(path):
        calls.append(path)
        if path == raw_path:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test did not release blocked scanner")
        return 123
    def completed(*args):
        callbacks.append(args)
        finished.set()
    service = SourceMetadataService(sidecar_reader=lambda _: 0,
                                    duration_scanner=scan, worker_factory=RealThread)
    try:
        service.ensure_duration_scan(raw_path, completed)
        assert entered.wait(3)
        worker = service._worker
        service.ensure_duration_scan(newer, completed)
        assert service._worker is worker
        assert calls == [raw_path]
        release.set()
        assert finished.wait(3)
        worker.join(3)
        assert not worker.is_alive()
        assert calls == [raw_path, newer]
        assert callbacks == [(newer, 123)]
    finally:
        release.set()
        service.close()


def test_callback_failure_does_not_strand_latest_scan(raw_path, tmp_path):
    newer = str(tmp_path / "next.raw")
    Path(newer).write_bytes(b"new")
    callbacks = []
    service = SourceMetadataService(sidecar_reader=lambda _: 123)
    def failed_callback(*args):
        service.ensure_duration_scan(newer, lambda *value: callbacks.append(value))
        raise RuntimeError("callback failed")
    service.ensure_duration_scan(raw_path, failed_callback)
    service._worker.run()
    assert callbacks == [(newer, 123)]
    assert service._active is None
    assert service._worker is None
