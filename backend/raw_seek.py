"""Use a verified EVT3 bookmark to feed the existing Metavision decoder."""

import os
import struct
from contextlib import ExitStack

import numpy as np

from backend.raw_metadata import (
    MAX_HEADER_BYTES, TMP_INDEX_RECORD_DTYPE, TMP_INDEX_RECORD_SIZE,
    _tmp_index_payload_start, raw_tmp_index_path,
)

_PERIOD_US = 2000
_LOOKBACK_SLOTS = 80_000 // _PERIOD_US


def _header(handle):
    data = handle.read(MAX_HEADER_BYTES)
    end = _tmp_index_payload_start(data)
    if end is None:
        raise ValueError("Missing RAW header")
    return data[:end].splitlines(), end


def _bookmark(raw, index, start_us):
    lines, base = _header(raw)
    metadata, index_base = _header(index)
    size = os.fstat(raw.fileno()).st_size
    if (b"% evt 3.0" not in lines or not set(lines).issubset(metadata)
            or b"% index_version 2.0" not in metadata
            or b"% bookmark_period_us 2000" not in metadata
            or b"% size " + str(size).encode() not in metadata
            or (size - base) % 2):
        return None
    shift = int(next(line.split()[-1] for line in metadata if line.startswith(b"% ts_shift_us ")))
    # Leave 60 ms for decoder state to settle before the requested window.
    slot = (start_us - 60_000) // _PERIOD_US
    raw.seek(base)
    first, = struct.unpack("<H", raw.read(2))
    if first >> 12 != 8 or shift != ((first & 4095) - 1) * 4096:
        return None

    # Sparse intervals can repeat an old bookmark. Read the neighborhood
    # once and check each entry against its own slot, newest first.
    index.seek(index_base + (slot - _LOOKBACK_SLOTS) * TMP_INDEX_RECORD_SIZE)
    length = (_LOOKBACK_SLOTS + 1) * TMP_INDEX_RECORD_SIZE
    records = index.read(length)
    if len(records) != length:
        return None
    for distance in range(_LOOKBACK_SLOTS + 1):
        pos = (_LOOKBACK_SLOTS - distance) * TMP_INDEX_RECORD_SIZE
        timestamp, offset, _ = struct.unpack_from(TMP_INDEX_RECORD_DTYPE, records, pos)
        if (0 < timestamp <= (slot - distance) * _PERIOD_US <= timestamp + 10_000
                and base < offset < size and (offset - base) % 2 == 0):
            prefix = _verified_prefix(raw, base, first, shift, timestamp, offset)
            if prefix is not None:
                return prefix
    return None


def _verified_prefix(raw, base, first, shift, timestamp, offset):
    # A bookmark points to TIME_LOW. Verify it against the preceding TIME_HIGH
    # and start at that complete word, never in the middle of a vector event.
    begin = max(base, offset - 131072)
    raw.seek(begin)
    words = np.frombuffer(raw.read(offset - begin + 2), dtype="<u2")
    highs = np.flatnonzero(words >> 12 == 8)
    high, low = divmod(timestamp + shift, 4096)
    if (not len(highs) or words[-1] != (0x6000 | low)
            or words[highs[-1]] != (0x8000 | (high & 4095))):
        return None
    raw.seek(begin + int(highs[-1]) * 2)
    # Replay only the clock words of the skipped prefix, including rollovers.
    # No pixel events are synthesized. The SDK still slices and decodes events.
    ticks = np.arange(first & 4095, high, dtype=np.uint32)
    return ((ticks & 4095) | 0x8000).astype("<u2").tobytes()


class _IndexedStream:
    """RawReaderBase stream interface for an already positioned file."""

    def __init__(self, raw, prefix):
        self.raw = raw
        self.prefix = prefix

    def poll_buffer(self):
        self.data = self.prefix + self.raw.read(200_000)
        self.prefix = b""
        return 1 if self.data else -1

    def get_latest_raw_data(self):
        return np.frombuffer(self.data, dtype=np.uint8)

    def stop(self):
        self.raw.close()

    def stop_log_raw_data(self):
        pass  # File replay never records a live stream.


def use_indexed_raw_seek(iterator, path, start_us):
    """Keep the original SDK stream untouched for unsupported or stale indexes."""
    if not 200_000 <= start_us <= 3_600_000_000 or not str(path).lower().endswith(".raw"):
        return False
    reader = getattr(iterator, "reader", None)
    if type(reader).__name__ != "RawReaderBase" or not hasattr(reader, "i_events_stream"):
        return False
    with ExitStack() as files:
        try:
            raw = files.enter_context(open(path, "rb"))
            with raw_tmp_index_path(path).open("rb") as index:
                if os.fstat(index.fileno()).st_mtime_ns < os.fstat(raw.fileno()).st_mtime_ns:
                    return False
                prefix = _bookmark(raw, index, start_us)
        except (OSError, ValueError, StopIteration, struct.error):
            return False
        if prefix is None:
            return False
        reader.i_events_stream.stop()
        reader.i_events_stream = _IndexedStream(raw, prefix)
        files.pop_all()
        return True
