# Windows inference client
import queue
import logging
import time
from threading import Event, Lock

import zmq
from PyQt6.QtCore import QThread, pyqtSignal

from backend.protocol import LOCAL_ROI_CONTEXT, LOCAL_TIMING_CONTEXT
from backend.settings import (
    DEFAULT_INFERENCE_HOST,
    DEFAULT_INFERENCE_PORT,
    DEFAULT_NETWORK_TIMEOUT_MS,
)
from backend.zmq_protocol import (
    configure_socket_limits,
    receive_response,
    send_request,
)


LOGGER = logging.getLogger(__name__)


class NetworkThread(QThread):
    # Keep the opaque generation token on the local Qt hop.  The UI boundary
    # performs a second check, so a reply that was already queued when a
    # camera/ROI transition starts cannot repopulate stale predictions.
    result_signal = pyqtSignal(object, "qint64", object)

    def __init__(
        self,
        input_queue,
        host=DEFAULT_INFERENCE_HOST,
        port=DEFAULT_INFERENCE_PORT,
        request_timeout_ms=DEFAULT_NETWORK_TIMEOUT_MS,
    ):
        super().__init__()
        self.input_queue = input_queue
        self.endpoint = f"tcp://{host}:{port}"
        self.request_timeout_ms = max(1, int(request_timeout_ms))
        self.cooperative_stop_timeout_ms = max(
            1000,
            min(5000, (self.request_timeout_ms * 2) + 500),
        )
        self.context = None
        self.socket = None
        self._stop_requested = Event()
        self._last_error = None
        self._generation = object()
        self._generation_lock = Lock()
        self._generation_enabled = Event()
        self._generation_enabled.set()
        self._priority_payload = None

    def run(self):
        """与本机或 WSL 推理服务通信。"""
        try:
            if self._stop_requested.is_set():
                return
            self.context = zmq.Context()
            self._open_socket()
            while not self._stop_requested.is_set():
                if not self._generation_enabled.wait(timeout=0.2):
                    continue
                data, request_generation = self._get_latest_payload_for_generation()
                if data is None:
                    continue

                timestamp = 0
                if isinstance(data, dict) and "timestamp" in data:
                    timestamp = int(data["timestamp"])

                try:
                    request_context = self._send_payload(data)
                    result = self._recv_result()
                    result = self._attach_request_context(result, request_context)
                    self._emit_result_if_current(
                        result,
                        timestamp,
                        request_generation,
                    )
                except zmq.Again:
                    self._retry_config_if_current(data, request_generation)
                    self._emit_error_once(
                        "通信超时：请确认推理服务已启动",
                        timestamp,
                        request_generation,
                    )
                    self._reset_socket()
                except zmq.ZMQError as exc:
                    if not self._stop_requested.is_set():
                        self._retry_config_if_current(data, request_generation)
                        self._emit_error_once(
                            f"通信异常：{exc}",
                            timestamp,
                            request_generation,
                        )
                        self._reset_socket()
                except Exception as exc:
                    if not self._stop_requested.is_set():
                        self._emit_error_once(
                            f"响应解析异常：{exc}",
                            timestamp,
                            request_generation,
                        )
                        self._reset_socket()
        except Exception as exc:
            if not self._stop_requested.is_set():
                LOGGER.exception("Inference network thread failed")
                self._emit_error_once(
                    f"推理网络线程异常：{exc}", 0, self._generation, allow_paused=True,
                )
        finally:
            self._close_socket()
            if self.context is not None:
                self.context.term()
                self.context = None

    def _get_latest_payload_for_generation(self):
        # Wait for readiness without removing an item. Only dequeue under
        # the generation lock, after checking for a transition and CONFIG.
        pending = self.input_queue
        with pending.not_empty:
            if (not pending.queue and self._priority_payload is None
                    and not self._stop_requested.is_set()):
                pending.not_empty.wait(timeout=0.2)
        with self._generation_lock:
            if self._stop_requested.is_set() or not self._generation_enabled.is_set():
                return None, None
            if self._priority_payload is not None:
                data = self._priority_payload
                self._priority_payload = None
                return data, self._generation
            try:
                return pending.get_nowait(), self._generation
            except queue.Empty:
                return None, None

    def invalidate_generation(self):
        """Discard in-flight replies and pause dequeuing until the new source is ready."""
        with self._generation_lock:
            self._generation = object()
            self._generation_enabled.clear()
            self._priority_payload = None
            self._last_error = None
            self._discard_pending_input()
            return self._generation

    def replace_pending_payload(self, payload):
        """Install a control payload that is consumed before queued event data."""
        with self._generation_lock:
            self._priority_payload = payload
        with self.input_queue.not_empty:
            self.input_queue.not_empty.notify_all()

    def _retry_config_if_current(self, payload, generation):
        if not isinstance(payload, dict) or payload.get("msg_type") != "CONFIG":
            return
        with self._generation_lock:
            if (
                not self._stop_requested.is_set()
                and self._generation_enabled.is_set()
                and generation is self._generation
                and self._priority_payload is None
            ):
                self._priority_payload = payload

    def resume_generation(self):
        with self._generation_lock:
            self._generation_enabled.set()

    def is_generation_current(self, generation):
        with self._generation_lock:
            return generation is self._generation

    def _discard_pending_input(self):
        while True:
            try:
                self.input_queue.get_nowait()
            except (AttributeError, queue.Empty):
                return

    def _open_socket(self):
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.request_timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.request_timeout_ms)
        configure_socket_limits(self.socket)
        try:
            self.socket.setsockopt(zmq.IMMEDIATE, 1)
            self.socket.setsockopt(zmq.REQ_RELAXED, 1)
            self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
        except (AttributeError, zmq.ZMQError):
            pass
        self.socket.connect(self.endpoint)

    def _recv_result(self):
        return receive_response(self.socket)

    def _send_payload(self, payload):
        request_context = {}
        wire_payload = payload
        if isinstance(payload, dict) and (
            LOCAL_ROI_CONTEXT in payload or LOCAL_TIMING_CONTEXT in payload
        ):
            wire_payload = dict(payload)
            if LOCAL_ROI_CONTEXT in wire_payload:
                request_context["roi"] = wire_payload.pop(LOCAL_ROI_CONTEXT)
            if LOCAL_TIMING_CONTEXT in wire_payload:
                timing = dict(wire_payload.pop(LOCAL_TIMING_CONTEXT))
                timing["request_sent_at"] = time.perf_counter()
                request_context["timing"] = timing
        send_request(self.socket, wire_payload)
        return request_context

    @staticmethod
    def _attach_request_context(result, request_context, now=None):
        if (
            isinstance(result, dict)
            and result.get("msg_type") == "PREDICTION"
        ):
            result = dict(result)
            if "roi" in request_context:
                result["effective_roi"] = request_context["roi"]
            timing = request_context.get("timing")
            if timing is not None:
                response_received_at = (
                    time.perf_counter() if now is None else float(now)
                )
                request_sent_at = float(
                    timing.get("request_sent_at", response_received_at)
                )
                payload_ready_at = float(
                    timing.get("payload_ready_at", request_sent_at)
                )
                payload_started_at = float(
                    timing.get("payload_started_at", payload_ready_at)
                )
                window_ready_at = float(
                    timing.get("window_ready_at", payload_started_at)
                )
                result[LOCAL_TIMING_CONTEXT] = window_ready_at
                round_trip_ms = max(
                    0.0, (response_received_at - request_sent_at) * 1000.0
                )
                inference_ms = max(0.0, float(result.get("inference_ms", 0.0)))
                result["latency_ms"] = {
                    "window_wait": max(
                        0.0, (payload_started_at - window_ready_at) * 1000.0
                    ),
                    "payload_build": max(
                        0.0, (payload_ready_at - payload_started_at) * 1000.0
                    ),
                    "queue_wait": max(
                        0.0, (request_sent_at - payload_ready_at) * 1000.0
                    ),
                    "zmq": max(0.0, round_trip_ms - inference_ms),
                    "inference": inference_ms,
                    "end_to_end": max(
                        0.0, (response_received_at - window_ready_at) * 1000.0
                    ),
                }
                if "stage_ms" in result:
                    result["latency_ms"].update(result["stage_ms"])
        return result

    def _close_socket(self):
        if self.socket is not None:
            self.socket.close(linger=0)
            self.socket = None

    def _reset_socket(self):
        self._close_socket()
        if not self._stop_requested.is_set():
            self._open_socket()

    def _emit_result_if_current(self, result, timestamp, generation):
        with self._generation_lock:
            if (
                self._stop_requested.is_set()
                or generation is not self._generation
                or not self._generation_enabled.is_set()
            ):
                return
            self._last_error = None
        self.result_signal.emit(result, timestamp, generation)

    def _emit_error_once(self, message, timestamp, generation, allow_paused=False):
        with self._generation_lock:
            if (
                self._stop_requested.is_set()
                or generation is not self._generation
                or (not allow_paused and not self._generation_enabled.is_set())
                or message == self._last_error
            ):
                return False
            self._last_error = message
        self.result_signal.emit(message, timestamp, generation)
        return True

    def stop(self):
        self._stop_requested.set()
        self._generation_enabled.set()
        with self.input_queue.not_empty:
            self.input_queue.not_empty.notify_all()
