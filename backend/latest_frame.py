"""Keep at most one pending display frame and one UI wake-up."""

from threading import Lock
from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class DisplayDeliveryMetrics:
    submitted: int
    overwritten: int
    delivered: int
    wait_p95_ms: float

    @property
    def overwrite_percent(self):
        return 100.0 * self.overwritten / self.submitted if self.submitted else 0.0

    def format_log(self):
        return (
            f"[Display delivery] submitted={self.submitted}, delivered={self.delivered}, "
            f"overwritten={self.overwritten} ({self.overwrite_percent:.1f}%), "
            f"mailbox wait p95={self.wait_p95_ms:.2f} ms"
        )


class LatestFrameMailbox:
    """submit may run on a producer; begin/clear/drain run on the UI thread.

    Frames are already owned snapshots from PlaybackCoordinator. The scheduler
    queues a notification without retaining an image in the event queue.
    """

    def __init__(self, schedule, clock=None):
        self._schedule = schedule
        self._clock = clock
        self._lock = Lock()
        self._source = None
        self._deliver = None
        self._pending = None
        self._scheduled = False
        self._submitted = 0
        self._overwritten = 0
        self._delivered = 0
        self._wait_samples = deque(maxlen=10000) if clock is not None else None

    def take_metrics(self):
        """Atomically consume interval counters and bounded delivery samples.

        Counts span source changes; clearing a source is not an overload drop.
        Wait measures mailbox submission to delivery, not sensor capture age.
        """
        if self._wait_samples is None:
            return None
        with self._lock:
            submitted, overwritten, delivered = (
                self._submitted, self._overwritten, self._delivered
            )
            samples = list(self._wait_samples)
            self._submitted = self._overwritten = self._delivered = 0
            self._wait_samples.clear()
        samples.sort()
        p95 = samples[math.ceil(len(samples) * .95) - 1] if samples else 0.0
        return DisplayDeliveryMetrics(submitted, overwritten, delivered, p95)

    def begin_source(self, deliver):
        token = object()
        with self._lock:
            self._source = token
            self._deliver = deliver
            self._pending = None
            # An existing wake-up can service the new source. Keeping this
            # flag avoids adding a second notification after a source switch.
        return token

    def clear(self):
        with self._lock:
            self._source = None
            self._deliver = None
            self._pending = None

    def submit(self, token, image, timestamp):
        with self._lock:
            if token is not self._source or self._deliver is None:
                return False
            if self._clock is not None:
                self._submitted += 1
                if self._pending is not None:
                    self._overwritten += 1
                self._submitted_at = self._clock()
            self._pending = (image, int(timestamp))
            notify = not self._scheduled
            self._scheduled = True
        if notify:
            self._schedule()
        return True

    def drain(self):
        with self._lock:
            frame = self._pending
            deliver = self._deliver
            self._pending = None
            if frame is not None and self._clock is not None:
                self._delivered += 1
                self._wait_samples.append(max(0.0, self._clock() - self._submitted_at) * 1000.0)
        try:
            if frame is not None and deliver is not None:
                deliver(*frame)
        finally:
            with self._lock:
                notify = self._pending is not None
                if not notify:
                    self._scheduled = False
            # Keep the wake-up reserved while painting. New arrivals only
            # replace the pending frame and schedule once after painting ends.
            if notify:
                self._schedule()
