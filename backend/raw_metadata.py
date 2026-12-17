import json
import logging
import struct
from pathlib import Path
from threading import Event
from typing import Optional

LOGGER = logging.getLogger(__name__)
TMP_INDEX_RECORD_DTYPE = "<QqI"
TMP_INDEX_RECORD_SIZE = struct.calcsize(TMP_INDEX_RECORD_DTYPE)
TMP_INDEX_INVALID_TIMESTAMP = (1 << 64) - 1
MAX_DURATION_US = (1 << 63) - 1
INDEX_CHUNK_BYTES = TMP_INDEX_RECORD_SIZE * 4096
MAX_HEADER_BYTES = 65536
MAX_INFO_BYTES = 65536


def raw_info_sidecar_path(input_path):
    raw_path = Path(input_path)
    return raw_path.with_name(f"{raw_path.stem}_info.json")


def raw_tmp_index_path(input_path):
    raw_path = Path(input_path)
    return raw_path.with_name(f"{raw_path.name}.tmp_index")


def raw_duration_from_sidecar(input_path, cancel_event: Optional[Event] = None):
    tmp_index_duration = raw_duration_from_tmp_index(input_path, cancel_event)
    if tmp_index_duration > 0:
        return tmp_index_duration
    if cancel_event is not None and cancel_event.is_set():
        return 0
    return raw_duration_from_info_json(input_path)


def raw_duration_from_info_json(input_path):
    info_path = raw_info_sidecar_path(input_path)
    if not info_path.exists():
        return 0
    try:
        with info_path.open("r", encoding="utf-8") as handle:
            text = handle.read(MAX_INFO_BYTES + 1)
            if len(text) > MAX_INFO_BYTES:
                return 0
            info = json.loads(text)
    except (OSError, ValueError, UnicodeError):
        return 0
    if not isinstance(info, dict):
        return 0
    return valid_duration(info.get("duration"))


def valid_duration(value) -> int:
    if isinstance(value, bool):
        return 0
    try:
        duration = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return duration if 0 < duration <= MAX_DURATION_US else 0


def raw_duration_from_tmp_index(input_path, cancel_event: Optional[Event] = None):
    tmp_index_path = raw_tmp_index_path(input_path)
    if not tmp_index_path.exists():
        return 0

    raw_size = _raw_file_size(input_path)
    max_timestamp_us = 0
    try:
        with tmp_index_path.open("rb") as handle:
            # Bound malformed headers and memory use independently of file size.
            header = handle.read(MAX_HEADER_BYTES)
            payload_start = _tmp_index_payload_start(header)
            if payload_start is None:
                return 0
            handle.seek(payload_start)
            while cancel_event is None or not cancel_event.is_set():
                payload = handle.read(INDEX_CHUNK_BYTES)
                if not payload:
                    return max_timestamp_us
                complete_bytes = len(payload) // TMP_INDEX_RECORD_SIZE * TMP_INDEX_RECORD_SIZE
                for timestamp_us, byte_offset, _ in struct.iter_unpack(
                    TMP_INDEX_RECORD_DTYPE, payload[:complete_bytes]
                ):
                    if _valid_tmp_index_bookmark(timestamp_us, byte_offset, raw_size):
                        max_timestamp_us = max(max_timestamp_us, int(timestamp_us))
                if complete_bytes != len(payload):
                    return max_timestamp_us  # Ignore an incomplete trailing bookmark.
    except OSError:
        return 0
    return 0  # A cancelled scan must not publish a partial duration.


def compute_raw_duration(input_path, cancel_event: Optional[Event] = None, *, check_sidecar=True):
    duration = raw_duration_from_sidecar(input_path, cancel_event) if check_sidecar else 0
    if duration > 0:
        return duration

    reader = None
    try:
        if cancel_event is not None and cancel_event.is_set():
            return 0
        from metavision_core.event_io.raw_reader import RawReader

        reader = RawReader(str(input_path))
        duration = 0
        while not reader.is_done():
            if cancel_event is not None and cancel_event.is_set():
                return 0
            events = reader.load_n_events(10000)
            if len(events):
                duration = max(duration, int(events["t"][-1]))
        return valid_duration(duration)
    except Exception as exc:
        LOGGER.warning("Failed to compute RAW duration for %s: %s", input_path, exc)
        return 0

    finally:
        if reader is not None:
            stream = getattr(reader, "i_events_stream", None)
            if stream is not None:
                try:
                    stream.stop()
                except Exception:
                    LOGGER.exception("Failed to stop RAW metadata reader for %s", input_path)


def _tmp_index_payload_start(payload):
    for marker in (b"% end\n", b"% end\r\n"):
        header_end = payload.find(marker)
        if header_end >= 0:
            return header_end + len(marker)
    return None


def _raw_file_size(input_path):
    try:
        return Path(input_path).stat().st_size
    except OSError:
        return None


def _valid_tmp_index_bookmark(timestamp_us, byte_offset, raw_size):
    if timestamp_us <= 0 or timestamp_us > MAX_DURATION_US or byte_offset < 0:
        return False
    if raw_size is not None and byte_offset > raw_size:
        return False
    return True
