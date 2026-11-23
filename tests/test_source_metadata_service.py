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


def test_metadata_service_uses_and_caches_raw_sidecar_duration(raw_path):
    calls = []
    service = SourceMetadataService(
        sidecar_reader=lambda path: calls.append(path) or 1234,
        duration_scanner=lambda _path: 9999,
    )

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
    assert service.duration_hint(raw_path) == expected
    assert len(calls) == (1 if change == "delete" else 2)
    if change == "delete":
        assert not service.record_duration(raw_path, 999)
        assert not service.ensure_duration_scan(raw_path)


def test_sidecar_change_invalidates_cached_duration(raw_path):
    sidecar = raw_info_sidecar_path(raw_path)
    sidecar.write_text(json.dumps({"duration": 100}), encoding="utf-8")
    service = SourceMetadataService()
    assert service.duration_hint(raw_path) == 100
    previous = sidecar.stat()
    sidecar.write_text(json.dumps({"duration": 200}), encoding="utf-8")
    os.utime(sidecar, ns=(previous.st_atime_ns, previous.st_mtime_ns + 1000000000))
    assert service.duration_hint(raw_path) == 200


@pytest.mark.parametrize("old_finishes_first", [True, False])
def test_old_scan_cannot_notify_or_overwrite_replacement_file_duration(raw_path, old_finishes_first):
    workers, callbacks = [], []

    def factory(**kwargs):
        worker = DeferredThread(**kwargs)
        workers.append(worker)
        return worker

    duration = [100]
    service = SourceMetadataService(sidecar_reader=lambda _: 0,
                                    duration_scanner=lambda _: duration[0], worker_factory=factory)
    assert service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(("old", args)))
    Path(raw_path).write_bytes(b"replacement file with different length")
    assert service.ensure_duration_scan(raw_path, lambda *args: callbacks.append(("new", args)))
    if old_finishes_first:
        workers[0].run()
        assert callbacks == []
        assert not service.ensure_duration_scan(raw_path)
        duration[0] = 200
        workers[1].run()
    else:
        duration[0] = 200
        workers[1].run()
        duration[0] = 100
        workers[0].run()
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
