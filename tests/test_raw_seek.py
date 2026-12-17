import os
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.raw_seek import use_indexed_raw_seek


class RawReaderBase:
    def __init__(self):
        self.i_events_stream = Mock()


@pytest.fixture
def recording(tmp_path):
    raw = tmp_path / "sample.raw"
    index = tmp_path / "sample.raw.tmp_index"
    header = b"% evt 3.0\n% end\n"
    # A clock rollover between the first word and the bookmark.
    shift = 4093 * 4096
    high, low = divmod(198_000 + shift, 4096)
    offset = len(header) + 6
    raw.write_bytes(header + struct.pack("<5H", 0x8FFE, 0x6000, 0x8000 | (high & 4095),
                                         0x6000 | low, 0x0001))
    index.write_bytes(
        b"% evt 3.0\n% index_version 2.0\n% bookmark_period_us 2000\n"
        + f"% size {raw.stat().st_size}\n% ts_shift_us {shift}\n% end\n".encode()
        + bytes(100 * 20) + struct.pack("<QqI", 198_000, offset, 0)
    )
    return raw, index


def test_raw_seek_preserves_clock_wrap_and_reads_from_verified_high(recording):
    raw, _ = recording
    iterator = SimpleNamespace(reader=RawReaderBase())
    original = iterator.reader.i_events_stream
    assert use_indexed_raw_seek(iterator, raw, 260_000)
    original.stop.assert_called_once()
    stream = iterator.reader.i_events_stream
    try:
        assert stream.poll_buffer() > 0
        data = stream.get_latest_raw_data().tobytes()
        assert struct.unpack_from("<3H", data) == (0x8FFE, 0x8FFF, 0x8000)
        assert data.endswith(raw.read_bytes()[-6:])
        assert stream.poll_buffer() < 0
    finally:
        stream.stop()
    assert stream.raw.closed


@pytest.mark.parametrize("distance, expected", [(1, True), (40, True), (41, False)])
def test_seek_reuses_verified_earlier_bookmark_only_within_bound(recording, distance, expected):
    raw, index = recording
    # Append invalid offsets after the verified slot. Never trust the new
    # entry just because its timestamp is close to the desired time.
    with index.open("ab") as handle:
        for n in range(distance):
            handle.write(struct.pack("<QqI", 200_000 + n * 2000, 1 << 40, 0))
    iterator = SimpleNamespace(reader=RawReaderBase())
    original = iterator.reader.i_events_stream
    assert use_indexed_raw_seek(iterator, raw, 260_000 + distance * 2000) is expected
    if expected:
        original.stop.assert_called_once()
        iterator.reader.i_events_stream.stop()
    else:
        original.stop.assert_not_called()


def test_sparse_region_checks_repeated_bookmark_at_its_original_slot(recording):
    raw, index = recording
    entries = index.read_bytes()
    index.write_bytes(entries + entries[-20:] * 30)
    iterator = SimpleNamespace(reader=RawReaderBase())
    assert use_indexed_raw_seek(iterator, raw, 320_000)
    iterator.reader.i_events_stream.stop()


@pytest.mark.parametrize("case", ["missing", "stale", "truncated", "offset", "clock", "version"])
def test_unusable_index_keeps_original_reader(recording, case):
    raw, index = recording
    if case == "missing":
        index.unlink()
    elif case == "stale":
        os.utime(index, (100, 100))
    elif case == "truncated":
        index.write_bytes(index.read_bytes()[:-1])
    elif case == "offset":
        index.write_bytes(index.read_bytes()[:-12] + struct.pack("<qI", 1 << 40, 0))
    elif case == "clock":
        index.write_bytes(index.read_bytes()[:-20] + struct.pack("<Q", 198_001) + index.read_bytes()[-12:])
    else:
        index.write_bytes(index.read_bytes().replace(b"2.0", b"3.0"))
    iterator = SimpleNamespace(reader=RawReaderBase())
    original = iterator.reader.i_events_stream
    assert not use_indexed_raw_seek(iterator, raw, 260_000)
    assert iterator.reader.i_events_stream is original
    original.stop.assert_not_called()
