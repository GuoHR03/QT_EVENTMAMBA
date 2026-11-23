"""Cache durations by file identity and discard obsolete background scans."""

import logging
import threading
from pathlib import Path

from backend.raw_metadata import (
    compute_raw_duration, raw_duration_from_sidecar,
    raw_info_sidecar_path, raw_tmp_index_path,
)


LOGGER = logging.getLogger(__name__)


class SourceMetadataService:
    def __init__(self, sidecar_reader=None, duration_scanner=None, worker_factory=None):
        self._sidecar_reader = sidecar_reader or raw_duration_from_sidecar
        self._duration_scanner = duration_scanner or compute_raw_duration
        self._worker_factory = worker_factory or threading.Thread
        self._duration_cache = {}
        self._duration_scans = set()
        self._lock = threading.Lock()

    def duration_hint(self, input_path):
        input_path = str(input_path or "")
        if not input_path:
            return 0
        stamp = _metadata_stamp(input_path)
        with self._lock:
            cached = self._duration_cache.get(input_path)
            if stamp is not None and cached is not None and cached[0] == stamp:
                return cached[1]
            self._duration_cache.pop(input_path, None)
        if stamp is None or not _is_raw_file(input_path):
            return 0

        duration_us = max(0, int(self._sidecar_reader(input_path) or 0))
        # A sidecar can be regenerated concurrently. Do not return a value
        # read across different versions, or attach it to a replacement RAW.
        if _metadata_stamp(input_path) != stamp:
            return 0
        if duration_us > 0:
            with self._lock:
                self._duration_cache[input_path] = (stamp, duration_us)
        return duration_us

    def record_duration(self, input_path, duration_us):
        return self._store_duration(str(input_path or ""), duration_us)

    def _store_duration(self, input_path, duration_us, expected_source=None):
        duration_us = max(0, int(duration_us or 0))
        if not input_path or duration_us <= 0:
            return False
        stamp = _metadata_stamp(input_path)
        if stamp is None or (expected_source is not None and stamp[0] != expected_source):
            return False
        with self._lock:
            self._duration_cache[input_path] = (stamp, duration_us)
        return True

    def ensure_duration_scan(self, input_path, callback=None):
        input_path = str(input_path or "")
        if not _is_raw_file(input_path) or self.duration_hint(input_path) > 0:
            return False
        source_stamp = _file_stamp(input_path)
        if source_stamp is None:
            return False
        scan_key = (input_path, source_stamp)
        with self._lock:
            if scan_key in self._duration_scans:
                return False
            self._duration_scans.add(scan_key)
        try:
            worker = self._worker_factory(
                target=self._scan_duration,
                args=(input_path, source_stamp, callback),
                name="RawDurationScanner", daemon=True,
            )
            worker.start()
        except Exception:
            with self._lock:
                self._duration_scans.discard(scan_key)
            LOGGER.exception("Could not start RAW duration scan for %s", input_path)
            return False
        return True

    def _scan_duration(self, input_path, source_stamp, callback):
        try:
            duration_us = max(0, int(self._duration_scanner(input_path) or 0))
            # Scanners may create sidecars themselves, so only the RAW identity
            # must match. Cache the new sidecar stamps after scanning completes.
            if self._store_duration(input_path, duration_us, source_stamp):
                if callback is not None and _file_stamp(input_path) == source_stamp:
                    callback(input_path, duration_us)
        except Exception:
            LOGGER.exception("RAW duration scan failed for %s", input_path)
        finally:
            with self._lock:
                self._duration_scans.discard((input_path, source_stamp))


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
