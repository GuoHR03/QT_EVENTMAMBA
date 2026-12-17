import pickle
import queue
import threading
from pathlib import Path

import numpy as np
import pytest
import zmq

from backend.NetworkThread import NetworkThread
from backend.protocol import LOCAL_ROI_CONTEXT, LOCAL_TIMING_CONTEXT
from backend.zmq_protocol import ZmqProtocolError, decode_message, encode_message


@pytest.mark.parametrize("stage", ["context", "socket", "options", "connect"])
def test_initialization_failure_reports_error_and_cleans_partial_resources(monkeypatch, stage):
    closed, terminated, messages = [], [], []

    class Socket:
        def setsockopt(self, *args):
            if stage == "options":
                raise RuntimeError("socket option failed")

        def connect(self, endpoint):
            if stage == "connect":
                raise RuntimeError("socket connect failed")

        def close(self, linger):
            closed.append(linger)

    class Context:
        def socket(self, kind):
            if stage == "socket":
                raise RuntimeError("socket creation failed")
            return Socket()

        def term(self):
            terminated.append(True)

    def factory():
        if stage == "context":
            raise RuntimeError("context creation failed")
        return Context()

    monkeypatch.setattr("backend.NetworkThread.zmq.Context", factory)
    thread = NetworkThread(queue.Queue())
    generation = thread.invalidate_generation()
    thread.result_signal.connect(lambda *args: messages.append(args))
    thread.run()

    assert len(messages) == 1
    assert "failed" in messages[0][0]
    assert messages[0][2] is generation
    assert closed == ([0] if stage in ("options", "connect") else [])
    assert terminated == ([] if stage == "context" else [True])
    assert thread.socket is None and thread.context is None


def test_stop_before_run_does_not_allocate_network_resources(monkeypatch):
    def unexpected_context():
        raise AssertionError("Stopped thread must not create a context")

    monkeypatch.setattr("backend.NetworkThread.zmq.Context", unexpected_context)
    thread = NetworkThread(queue.Queue())
    thread.stop()
    thread.run()
    assert thread.context is None and thread.socket is None


def _write_tripwire(path):
    Path(path).write_text("executed", encoding="utf-8")


class _MaliciousPickle:
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return _write_tripwire, (self.path,)


class FakeWireSocket:
    def __init__(self, replies=()):
        self.replies = iter(replies)
        self.sent = []

    def send_multipart(self, frames):
        self.sent.append(list(frames))

    def recv_multipart(self):
        return next(self.replies)


def test_network_generation_drops_old_requests_and_prioritizes_replacement():
    input_queue = queue.Queue()
    input_queue.put_nowait({"msg_type": "EVENTS", "timestamp": 1})
    thread = NetworkThread(input_queue)

    old_payload, old_generation = thread._get_latest_payload_for_generation()
    assert old_payload["timestamp"] == 1

    new_generation = thread.invalidate_generation()
    assert new_generation != old_generation
    assert not thread.is_generation_current(old_generation)

    config = {"msg_type": "CONFIG", "width": 320, "height": 240}
    thread.replace_pending_payload(config)
    input_queue.put_nowait({"msg_type": "EVENTS", "timestamp": 2})
    thread.resume_generation()

    payload, generation = thread._get_latest_payload_for_generation()
    assert payload == config
    assert generation == new_generation
    payload, generation = thread._get_latest_payload_for_generation()
    assert payload["timestamp"] == 2
    assert generation == new_generation
    thread.stop()


def test_invalidating_generation_discards_old_priority_payload():
    thread = NetworkThread(queue.Queue())
    thread.replace_pending_payload({"msg_type": "CONFIG", "width": 640})

    thread.invalidate_generation()

    assert thread._priority_payload is None
    thread.stop()


def test_invalidating_generation_discards_only_pre_barrier_queue_items():
    input_queue = queue.Queue()
    input_queue.put_nowait({"msg_type": "EVENTS", "timestamp": 1})
    thread = NetworkThread(input_queue)

    generation = thread.invalidate_generation()
    input_queue.put_nowait({"msg_type": "EVENTS", "timestamp": 2})
    thread.resume_generation()

    payload, payload_generation = thread._get_latest_payload_for_generation()
    assert payload["timestamp"] == 2
    assert payload_generation == generation
    thread.stop()


def test_waiting_reader_preserves_first_new_payload_and_config(monkeypatch):
    from backend.event_processing import LatestQueue

    entered_get = threading.Event()
    pending = LatestQueue(1)
    wait = pending.not_empty.wait

    def observed_wait(timeout=None):
        entered_get.set()
        return wait(timeout=2)

    monkeypatch.setattr(pending.not_empty, "wait", observed_wait)
    thread = NetworkThread(pending)
    received = []
    reader = threading.Thread(target=lambda: received.append(thread._get_latest_payload_for_generation()))
    reader.start()
    assert entered_get.wait(timeout=1)
    generation = thread.invalidate_generation()
    config = {"msg_type": "CONFIG"}
    thread.replace_pending_payload(config)
    thread.resume_generation()
    events = {"msg_type": "EVENTS", "timestamp": 123}
    assert pending.publish(events)
    reader.join(timeout=1)
    assert not reader.is_alive()
    if received == [(None, None)]:  # Reader woke while paused.
        received[0] = thread._get_latest_payload_for_generation()
    assert received == [(config, generation)]
    assert thread._get_latest_payload_for_generation() == (events, generation)
    assert pending.empty()
    thread.stop()


def test_waiting_reader_uses_current_generation_after_switch(monkeypatch):
    pending = queue.Queue()
    thread = NetworkThread(pending)
    waiting = threading.Event()
    wait = pending.not_empty.wait

    def observed_wait(timeout=None):
        waiting.set()
        return wait(timeout=2)

    monkeypatch.setattr(pending.not_empty, "wait", observed_wait)
    received = []
    reader = threading.Thread(target=lambda: received.append(thread._get_latest_payload_for_generation()))
    reader.start()
    assert waiting.wait(1)
    generation = thread.invalidate_generation()
    thread.resume_generation()
    pending.put_nowait("first")
    reader.join(timeout=1)
    assert received == [("first", generation)]
    thread.stop()


def test_network_thread_encodes_config_and_events_without_object_serialization():
    thread = NetworkThread(queue.Queue())
    socket = FakeWireSocket()
    thread.socket = socket

    thread._send_payload(
        {
            "msg_type": "CONFIG",
            "width": 640,
            "height": 480,
            "prediction_mode": "center",
        }
    )
    thread._send_payload(
        {
            "msg_type": "EVENTS",
            "data": np.zeros((1024, 3), dtype=np.float32),
            "timestamp": 7,
            "cropped": True,
        }
    )

    assert len(socket.sent[0]) == 1
    assert decode_message(socket.sent[0])["msg_type"] == "CONFIG"
    assert len(socket.sent[1]) == 2
    decoded_events = decode_message(socket.sent[1])
    assert decoded_events["timestamp"] == 7
    assert decoded_events["data"].shape == (1024, 3)
    thread.stop()


def test_network_thread_strictly_decodes_valid_response():
    response = {
        "msg_type": "PREDICTION",
        "values": [0.25, 0.75],
        "cropped": True,
        "mode": "center",
    }
    thread = NetworkThread(queue.Queue())
    thread.socket = FakeWireSocket([encode_message(response)])

    assert thread._recv_result() == response
    thread.stop()


def test_network_thread_keeps_effective_roi_as_local_response_context():
    thread = NetworkThread(queue.Queue())
    socket = FakeWireSocket()
    thread.socket = socket
    payload = {
        "msg_type": "EVENTS",
        "data": np.zeros((1024, 3), dtype=np.float32),
        "timestamp": 7,
        "cropped": True,
        LOCAL_ROI_CONTEXT: (10, 20, 30, 40),
        LOCAL_TIMING_CONTEXT: {
            "window_ready_at": 1.0,
            "payload_started_at": 1.1,
            "payload_ready_at": 1.2,
        },
    }

    context = thread._send_payload(payload)
    sent = decode_message(socket.sent[0])
    result = thread._attach_request_context(
        {
            "msg_type": "PREDICTION",
            "values": [0.5, 0.5],
            "cropped": True,
            "mode": "center",
        },
        context,
    )

    assert LOCAL_ROI_CONTEXT not in sent
    assert LOCAL_TIMING_CONTEXT not in sent
    assert result["effective_roi"] == (10, 20, 30, 40)
    thread.stop()


def test_network_thread_attaches_latency_breakdown_to_prediction():
    result = NetworkThread._attach_request_context(
        {
            "msg_type": "PREDICTION",
            "values": [0.5, 0.5],
            "cropped": True,
            "mode": "center",
            "inference_ms": 100.0,
        },
        {
            "timing": {
                "window_ready_at": 1.0,
                "payload_started_at": 1.1,
                "payload_ready_at": 1.2,
                "request_sent_at": 1.5,
            }
        },
        now=1.8,
    )

    assert result[LOCAL_TIMING_CONTEXT] == 1.0
    assert result["latency_ms"] == {
        "window_wait": pytest.approx(100.0),
        "payload_build": pytest.approx(100.0),
        "queue_wait": pytest.approx(300.0),
        "zmq": pytest.approx(200.0),
        "inference": 100.0,
        "end_to_end": pytest.approx(800.0),
    }


def test_network_thread_preserves_stage_breakdown_without_changing_total_latency():
    stages = {"sampling": 5.0, "model": 10.0, "decode": 1.0}
    result = NetworkThread._attach_request_context(
        {"msg_type": "PREDICTION", "inference_ms": 20.0, "stage_ms": stages},
        {"timing": {"window_ready_at": 1.0, "request_sent_at": 1.0}},
        now=1.1,
    )
    assert {name: result["latency_ms"][name] for name in stages} == stages
    assert result["latency_ms"]["inference"] == 20.0
    assert result["latency_ms"]["zmq"] == pytest.approx(80.0)


def test_network_thread_rejects_malicious_pickle_response_without_execution(tmp_path):
    marker = tmp_path / "network-pickle-executed"
    malicious = pickle.dumps(_MaliciousPickle(marker))
    thread = NetworkThread(queue.Queue())
    thread.socket = FakeWireSocket([[malicious]])

    with pytest.raises(ZmqProtocolError):
        thread._recv_result()

    assert not marker.exists()
    thread.stop()


@pytest.mark.parametrize("failure_stage", ["send", "receive"])
@pytest.mark.parametrize("error_type", [zmq.Again, zmq.ZMQError])
def test_transport_failure_retries_config_before_events(monkeypatch, failure_stage, error_type):
    pending = queue.Queue()
    events = {"msg_type": "EVENTS", "timestamp": 1}
    config = {"msg_type": "CONFIG", "width": 320, "height": 240}
    pending.put_nowait(events)
    thread = NetworkThread(pending)
    thread.replace_pending_payload(config)
    sent = []
    resets = []

    class Context:
        def term(self):
            pass

    monkeypatch.setattr("backend.NetworkThread.zmq.Context", Context)
    monkeypatch.setattr(thread, "_open_socket", lambda: None)
    monkeypatch.setattr(thread, "_reset_socket", lambda: resets.append(True))

    def send(payload):
        sent.append(payload)
        if len(sent) == 1 and failure_stage == "send":
            raise error_type()
        if payload is events or len(sent) > 3:
            thread.stop()
        return {}

    def receive():
        if len(sent) == 1 and failure_stage == "receive":
            raise error_type()
        return {"msg_type": "STATUS"}

    monkeypatch.setattr(thread, "_send_payload", send)
    monkeypatch.setattr(thread, "_recv_result", receive)
    thread.run()

    assert sent == [config, config, events]
    assert resets == [True]


@pytest.mark.parametrize("transition", ["replace", "invalidate", "stop"])
def test_failed_config_does_not_override_new_session_state(transition):
    thread = NetworkThread(queue.Queue())
    old = {"msg_type": "CONFIG", "width": 640}
    new = {"msg_type": "CONFIG", "width": 320}
    thread.replace_pending_payload(old)
    payload, generation = thread._get_latest_payload_for_generation()
    if transition == "invalidate":
        thread.invalidate_generation()
        thread.replace_pending_payload(new)
        thread.resume_generation()
    elif transition == "replace":
        thread.replace_pending_payload(new)
    else:
        thread.stop()

    thread._retry_config_if_current(payload, generation)

    assert thread._priority_payload is (None if transition == "stop" else new)
    thread.stop()


def test_failed_event_payload_is_not_retried():
    thread = NetworkThread(queue.Queue())
    thread._retry_config_if_current({"msg_type": "EVENTS"}, thread._generation)
    assert thread._priority_payload is None
    thread.stop()
