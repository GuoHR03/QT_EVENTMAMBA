"""Bounded, cancellable RAW scans with a cache-only UI query path."""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Optional, Any, Protocol
import threading
from pathlib import Path

from backend.raw_metadata import (
    compute_raw_duration, raw_duration_from_sidecar,
    raw_info_sidecar_path, raw_tmp_index_path, valid_duration,
)


LOGGER = logging.getLogger(__name__)


class MetadataWorker(Protocol):
    def start(self) -> None: ...


@dataclass
class _Scan:
    path: str
    stamp: tuple
    callback: Optional[Callable[[str, int], None]]
    cancel: threading.Event = field(default_factory=threading.Event)


class SourceMetadataService:
    def __init__(self, sidecar_reader=None, duration_scanner=None, worker_factory=None,
                 cache_capacity: int = 64):
        if cache_capacity < 1:
            raise ValueError("Metadata cache capacity must be positive")
        self._sidecar_reader = sidecar_reader
        self._duration_scanner = duration_scanner
        self._worker_factory = worker_factory or threading.Thread
        self._duration_cache: OrderedDict[str, Any] = OrderedDict()
        self._cache_capacity = cache_capacity
        self._lock = threading.RLock()
        self._active: Optional[_Scan] = None
        self._pending: Optional[_Scan] = None
        self._worker: Optional[MetadataWorker] = None
        self._closed = False

    def duration_hint(self, input_path) -> int:
        """Read cached metadata without opening or parsing sidecar contents."""
        input_path = str(input_path or "")
        if not input_path:
            return 0
        stamp = _metadata_stamp(input_path)
        with self._lock:
            cached = self._duration_cache.get(input_path)
            if stamp is not None and cached is not None and cached[0] == stamp:
                self._duration_cache.move_to_end(input_path)
                return cached[1]
            self._duration_cache.pop(input_path, None)
        return 0

    def record_duration(self, input_path, duration_us) -> bool:
        return self._store_duration(str(input_path or ""), duration_us)

    def _store_duration(self, input_path, duration_us, expected_source=None) -> bool:
        duration_us = valid_duration(duration_us)
        if not input_path or duration_us <= 0:
            return False
        stamp = _metadata_stamp(input_path)
        if stamp is None or (expected_source is not None and stamp[0] != expected_source):
            return False
        with self._lock:
            if self._closed:
                return False
            self._duration_cache[input_path] = (stamp, duration_us)
            self._duration_cache.move_to_end(input_path)
            while len(self._duration_cache) > self._cache_capacity:
                self._duration_cache.popitem(last=False)
        return True

    def ensure_duration_scan(self, input_path, callback=None) -> bool:
        input_path = str(input_path or "")
        if not _is_raw_file(input_path) or self.duration_hint(input_path) > 0:
            return False
        source_stamp = _file_stamp(input_path)
        if source_stamp is None:
            return False
        with self._lock:
            if self._closed:
                return False
            for scan in (self._active, self._pending):
                if (scan is not None and not scan.cancel.is_set()
                        and (scan.path, scan.stamp) == (input_path, source_stamp)):
                    if callback is not None:
                        scan.callback = callback
                    return False
            scan = _Scan(input_path, source_stamp, callback)
            if self._active is not None:
                self._active.cancel.set()
                if self._pending is not None:
                    self._pending.cancel.set()
                self._pending = scan
                return True
            self._active = scan
            try:
                worker = self._worker_factory(
                    target=self._run_scans, args=(), name="RawDurationScanner", daemon=True,
                )
                self._worker = worker
                worker.start()
            except Exception:
                self._active = None
                self._worker = None
                LOGGER.exception("Could not start RAW duration scan for %s", input_path)
                return False
        return True

    def cancel_pending(self) -> None:
        """Cancel current and queued work, allowing subsequent playback."""
        with self._lock:
            if self._active is not None:
                self._active.cancel.set()
            if self._pending is not None:
                self._pending.cancel.set()
            self._pending = None

    def close(self) -> None:
        """Prevent new work and callbacks without blocking the UI."""
        with self._lock:
            self._closed = True
            self.cancel_pending()
            self._duration_cache.clear()

    def _read_duration(self, scan: _Scan) -> int:
        if scan.cancel.is_set():
            return 0
        stamp = _metadata_stamp(scan.path)
        if self._sidecar_reader is None:
            duration = raw_duration_from_sidecar(scan.path, scan.cancel)
        else:
            duration = self._sidecar_reader(scan.path)
        duration = valid_duration(duration)
        if duration and _metadata_stamp(scan.path) != stamp:
            return 0  # Do not cache a sidecar value read across two versions.
        if duration or scan.cancel.is_set():
            return duration
        if self._duration_scanner is None:
            return compute_raw_duration(scan.path, scan.cancel, check_sidecar=False)
        # Injected scanners retain the one-argument API; cancelled results
        # are suppressed even when an injected scanner cannot stop mid-read.
        return valid_duration(self._duration_scanner(scan.path))

    def _run_scans(self) -> None:
        while True:
            with self._lock:
                scan = self._active
            if scan is None:
                return
            try:
                duration = self._read_duration(scan)
                with self._lock:
                    if (not self._closed and not scan.cancel.is_set()
                            and self._store_duration(scan.path, duration, scan.stamp)
                            and scan.callback is not None
                            and _file_stamp(scan.path) == scan.stamp):
                        scan.callback(scan.path, duration)
            except Exception:
                LOGGER.exception("RAW duration scan failed for %s", scan.path)
            with self._lock:
                self._active = self._pending
                self._pending = None
                if self._active is None:
                    self._worker = None
                    return


def _is_raw_file(input_path):
    return bool(input_path) and str(input_path).lower().endswith(".raw")


def _file_stamp(path):
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _metadata_stamp(input_path):
    source = _file_stamp(input_path)
    if source is None:
        return None
    if _is_raw_file(input_path):
        return source, _file_stamp(raw_tmp_index_path(input_path)), _file_stamp(raw_info_sidecar_path(input_path))
    return (source,)
