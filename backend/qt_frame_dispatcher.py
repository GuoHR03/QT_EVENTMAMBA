"""Deliver coalesced camera frames on the dispatcher's Qt/UI thread."""

import logging

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal, pyqtSlot

from backend.latest_frame import LatestFrameMailbox


class QtFrameDispatcher(QObject):
    _frame_ready = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._mailbox = LatestFrameMailbox(self._frame_ready.emit)
        self._frame_ready.connect(self._drain, Qt.ConnectionType.QueuedConnection)
        self._metrics_timer = QTimer(self)
        self._metrics_timer.setInterval(5000)
        self._metrics_timer.timeout.connect(self._report_metrics)
        self._metrics_timer.start()

    def _report_metrics(self):
        metrics = self._mailbox.take_metrics()
        if metrics.submitted or metrics.delivered:
            logging.getLogger(__name__).info(metrics.format_log())

    def begin_source(self, deliver):
        return self._mailbox.begin_source(deliver)

    def clear(self):
        self._mailbox.clear()

    def submit(self, token, image, timestamp):
        return self._mailbox.submit(token, image, timestamp)

    @staticmethod
    def connect_image_signal(signal, callback):
        # Store the snapshot on the producer immediately. Sending the image
        # through a queued connection here would retain every old frame.
        signal.connect(callback, Qt.ConnectionType.DirectConnection)

    @pyqtSlot()
    def _drain(self):
        self._mailbox.drain()
