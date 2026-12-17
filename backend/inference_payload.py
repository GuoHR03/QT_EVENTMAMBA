import logging
import os
import time

import numpy as np

from backend.event_processing import build_inference_payload, put_latest, to_event_cd
from backend.event_pipeline import InferenceWindow
from backend.settings import performance_enabled
from backend.protocol import LOCAL_ROI_CONTEXT, LOCAL_TIMING_CONTEXT

LOGGER = logging.getLogger(__name__)


class InferencePayloadProcessor:
    """Convert one pre-sliced event window into one inference payload."""

    def __init__(
        self,
        width,
        height,
        target_queue,
        analysis_enabled,
        roi=None,
        roi_getter=None,
        payload_publisher=None,
    ):
        self._timing = performance_enabled()
        self.width = width
        self.height = height
        self.target_queue = target_queue
        self.analysis_enabled = analysis_enabled
        self.roi = roi
        self.roi_getter = roi_getter
        self.payload_publisher = payload_publisher
        self.sample_seed = None
        self._rng = np.random.default_rng()
        seed = os.getenv("UI_EVENT_SAMPLE_SEED", "").strip()
        if seed:
            if seed.isascii() and seed.isdigit() and len(seed) <= 10 and int(seed) < 2**32:
                self.sample_seed = int(seed)
                LOGGER.info("Deterministic window sampling seed=%s", self.sample_seed)
            else:
                LOGGER.warning("Invalid UI_EVENT_SAMPLE_SEED; using random sampling")

    def process(self, events):
        process_started_at = time.perf_counter() if self._timing else None
        if not self.analysis_enabled():
            return None

        roi_generation = None
        window_ready_at = process_started_at
        if isinstance(events, InferenceWindow):
            roi_generation = events.roi_generation
            roi = events.roi
            if events.ready_at > 0.0:
                window_ready_at = events.ready_at
            events = events.events
        else:
            roi = self.roi_getter() if self.roi_getter is not None else self.roi
        try:
            events = to_event_cd(events)
        except ValueError as exc:
            LOGGER.exception("Inference payload received invalid event data: %s", exc)
            return None

        if events is None or len(events) == 0 or self.target_queue is None:
            return None

        try:
            # Key by sensor time so skipping earlier windows cannot change
            # this window's sample. Do not reseed the global NumPy generator.
            rng = self._rng
            if self.sample_seed is not None:
                timestamp = int(events["t"][-1]) & ((1 << 64) - 1)
                rng = np.random.default_rng([self.sample_seed, timestamp])
            payload = build_inference_payload(
                events,
                width=self.width,
                height=self.height,
                roi=roi,
                fallback_normalization="crop",
                rng=rng,
            )
            if payload is None:
                return None
            payload[LOCAL_ROI_CONTEXT] = roi
            if self._timing:
                payload[LOCAL_TIMING_CONTEXT] = {
                    "window_ready_at": window_ready_at,
                    "payload_started_at": process_started_at,
                    "payload_ready_at": time.perf_counter(),
                }
            published = (self.payload_publisher(payload, roi_generation)
                         if self.payload_publisher is not None
                         else put_latest(self.target_queue, payload))
            return payload if published else None
        except Exception as exc:
            LOGGER.exception("Inference payload error: %s", exc)
            return None
