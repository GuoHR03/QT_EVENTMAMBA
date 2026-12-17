"""Present event frames and keep viewport geometry out of MainWindow."""

from dataclasses import dataclass
from typing import Callable, Optional, Protocol, Tuple

import numpy as np

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QImage, QPaintDevice, QPixmap
from PyQt6.QtWidgets import QLabel, QWidget

from .controller_ports import SourceController
from .prediction_overlay import draw_prediction
from .prediction_state import PredictionState
from .settings import AppSettings
from .ui_status import source_display_name
from .view_state import source_is_file


class FrameOverlay(Protocol):
    def draw(self, image: QPaintDevice, timestamp: int, width: int, height: int) -> object: ...


@dataclass(frozen=True)
class EventViewportPorts:
    controller: SourceController
    predictions: PredictionState
    settings: AppSettings
    camera_image_label: QLabel
    source_status_label: QLabel
    camera_viewport_widget: QWidget
    viewer_header_widget: QWidget
    playback_progress_widget: QWidget
    input_file_label: QLabel
    set_status_chip: Callable[[QLabel, str, str], None]
    frame_overlays: Tuple[FrameOverlay, ...] = ()
    on_overlay: Optional[Callable[[object], None]] = None


class EventViewportPresenter:
    def __init__(self, ports: EventViewportPorts):
        self.ports = ports
        self.prediction_visible = True
        self.frame_size: Optional[Tuple[int, int]] = None
        self.input_file_display_name: Optional[str] = None

    def set_prediction_visible(self, visible: bool) -> None:
        self.prediction_visible = visible

    def display_image(self, cv_img: np.ndarray, img_timestamp: int) -> None:
        ports = self.ports
        if hasattr(cv_img, "flags") and not cv_img.flags["C_CONTIGUOUS"]:
            cv_img = cv_img.copy()

        height, width = cv_img.shape[:2]
        grayscale = cv_img.ndim == 2 or cv_img.shape[2] == 1
        img_format = QImage.Format.Format_Grayscale8 if grayscale else QImage.Format.Format_BGR888
        bytes_per_line = cv_img.strides[0]

        frame_size = (width, height)
        if frame_size != self.frame_size:
            self.frame_size = frame_size
            self.fit()
            source_path = (
                ports.controller.input_file_path
                if source_is_file(ports.controller)
                else None
            )
            source_name = source_display_name(source_path)
            ports.set_status_chip(
                ports.source_status_label,
                f"{source_name}  {width}x{height}",
                "info",
            )

        q_img = QImage(cv_img.data, width, height, bytes_per_line, img_format)
        # Paint directly on the display pixmap to avoid detaching Qt's borrowed
        # BGR buffer. Grayscale overlays must retain their original luminance.
        surface = q_img if grayscale else QPixmap.fromImage(q_img)
        # Matching also evicts expired samples while the overlay is hidden.
        matched_prediction = ports.predictions.match_frame(img_timestamp)
        drawn = False
        if self.prediction_visible and matched_prediction is not None:
            drawn = draw_prediction(
                surface,
                matched_prediction,
                width,
                height,
                ports.settings.roi,
            )
        for overlay in ports.frame_overlays:
            overlay.draw(surface, img_timestamp, width, height)

        pixmap = surface if isinstance(surface, QPixmap) else QPixmap.fromImage(surface)
        target_size = ports.camera_image_label.size()
        # Qt still allocates a new pixmap for scaled(), even when the source
        # already matches the viewport.  Sensor-native and fitted views hit
        # this fast path frequently.
        if target_size.isValid() and pixmap.size() != target_size:
            pixmap = pixmap.scaled(
                target_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        ports.camera_image_label.setPixmap(pixmap)
        if drawn and ports.on_overlay is not None:
            ports.on_overlay(matched_prediction)

    def elide_input_file_name(self) -> None:
        ports = self.ports
        if self.input_file_display_name is None:
            return
        available_width = max(
            40,
            ports.input_file_label.contentsRect().width() - 16,
        )
        display_text = ports.input_file_label.fontMetrics().elidedText(
            self.input_file_display_name,
            Qt.TextElideMode.ElideMiddle,
            available_width,
        )
        ports.input_file_label.setText(display_text)

    def reset_frame_size(self) -> None:
        self.frame_size = None

    def set_input_file_display_name(self, name: str) -> None:
        self.input_file_display_name = str(name)

    def fit(self) -> None:
        ports = self.ports
        available = ports.camera_viewport_widget.contentsRect().size()
        if available.width() <= 0 or available.height() <= 0:
            return
        if available.width() < 320 or available.height() < 180:
            return

        target_width = max(1, available.width())
        target_height = max(1, available.height())
        if ports.camera_image_label.size() != QSize(target_width, target_height):
            ports.camera_image_label.setFixedSize(target_width, target_height)
        for aligned_widget in (
            ports.viewer_header_widget,
            ports.playback_progress_widget,
        ):
            if aligned_widget.width() != target_width:
                aligned_widget.setFixedWidth(target_width)
