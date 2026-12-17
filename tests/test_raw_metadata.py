import json
import struct
import pytest

from backend.raw_metadata import raw_duration_from_sidecar, raw_info_sidecar_path, raw_tmp_index_path


def test_raw_duration_from_sidecar_reads_metavision_info_json(tmp_path):
    raw_path = tmp_path / "recording.raw"
    sidecar_path = raw_info_sidecar_path(raw_path)
    sidecar_path.write_text(json.dumps({"duration": 654321}), encoding="utf-8")

    assert raw_duration_from_sidecar(raw_path) == 654321


def test_raw_duration_from_sidecar_reads_tmp_index_when_info_json_missing(tmp_path):
    raw_path = tmp_path / "recording.raw"
    raw_path.write_bytes(b"\0" * 500)
    tmp_index_path = raw_tmp_index_path(raw_path)
    tmp_index_path.write_bytes(
        b"% bookmark_period_us 2000\n% index_version 2.0\n% end\n"
        + struct.pack("<QqI", 2000, 100, 10)
        + struct.pack("<QqI", 4000, 450, 20)
        + struct.pack("<QqI", 6000, 9999, 30)
    )

    assert raw_duration_from_sidecar(raw_path) == 4000


def test_raw_duration_from_sidecar_ignores_tmp_index_sentinel_bookmarks(tmp_path):
    raw_path = tmp_path / "recording.raw"
    raw_path.write_bytes(b"\0" * 500)
    raw_tmp_index_path(raw_path).write_bytes(
        b"% bookmark_period_us 2000\n% index_version 2.0\n% end\n"
        + struct.pack("<QqI", (1 << 64) - 1, 289, 0)
        + struct.pack("<QqI", 2000, 100, 10)
        + struct.pack("<QqI", 4000, 450, 20)
    )

    assert raw_duration_from_sidecar(raw_path) == 4000


def test_raw_duration_from_sidecar_prefers_tmp_index_over_info_json(tmp_path):
    raw_path = tmp_path / "recording.raw"
    raw_path.write_bytes(b"\0" * 500)
    raw_info_sidecar_path(raw_path).write_text(json.dumps({"duration": 1234}), encoding="utf-8")
    raw_tmp_index_path(raw_path).write_bytes(
        b"% bookmark_period_us 2000\n% end\n"
        + struct.pack("<QqI", 4000, 450, 20)
    )

    assert raw_duration_from_sidecar(raw_path) == 4000


def test_raw_duration_from_sidecar_returns_zero_when_missing(tmp_path):
    assert raw_duration_from_sidecar(tmp_path / "missing.raw") == 0


@pytest.mark.parametrize("text", ['[]', 'null', '42', '"text"',
    '{"duration": 1e999}', '{"duration": -5}', '{"duration": true}',
    '{"duration": 9223372036854775808}', '{broken'])
def test_invalid_metadata_is_unknown_duration(tmp_path, text):
    path = tmp_path / "events.raw"
    raw_info_sidecar_path(path).write_text(text, encoding="utf-8")
    assert raw_duration_from_sidecar(path) == 0


def test_index_uses_bounded_reads_and_ignores_trailing_partial_record(tmp_path, monkeypatch):
    from pathlib import Path
    from backend.raw_metadata import INDEX_CHUNK_BYTES
    path = tmp_path / "events.raw"
    path.write_bytes(b"raw")
    count = INDEX_CHUNK_BYTES // 20 + 20
    raw_tmp_index_path(path).write_bytes(
        b"% end\r\n" + b"".join(struct.pack("<QqI", i, 1, 1) for i in range(count)) + b"partial")
    monkeypatch.setattr(Path, "read_bytes", lambda _: pytest.fail("unbounded read"))
    assert raw_duration_from_sidecar(path) == count - 1


def test_cancelled_index_does_not_return_partial_duration(tmp_path):
    from threading import Event
    path = tmp_path / "events.raw"
    raw_tmp_index_path(path).write_bytes(b"% end\n" + struct.pack("<QqI", 100, 0, 1))
    cancel = Event()
    cancel.set()
    assert raw_duration_from_sidecar(path, cancel) == 0


def test_raw_scan_cancellation_stops_native_stream(tmp_path, monkeypatch):
    import sys
    from threading import Event
    from types import SimpleNamespace
    import numpy as np
    from backend.raw_metadata import compute_raw_duration
    cancel = Event()
    stopped = []
    def load(count):
        cancel.set()
        return np.array([(100,)], dtype=[("t", "i8")])
    reader = SimpleNamespace(is_done=lambda: False, load_n_events=load,
                             i_events_stream=SimpleNamespace(stop=lambda: stopped.append(True)))
    monkeypatch.setitem(sys.modules, "metavision_core.event_io.raw_reader",
                        SimpleNamespace(RawReader=lambda path: reader))
    assert compute_raw_duration(tmp_path / "events.raw", cancel) == 0
    assert stopped == [True]
