"""Reusable video display widget converting OpenCV BGR frames to QPixmap."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QSizePolicy


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    """Convert an OpenCV BGR uint8 frame to a detached QImage."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


class VideoPreviewWidget(QLabel):
    """Aspect-ratio-preserving video canvas for live webcam and enrollment previews."""

    def __init__(self, placeholder: str = "Camera / Video Feed Inactive") -> None:
        super().__init__(placeholder)
        self._placeholder = placeholder
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "background-color: #11161d; color: #8b9bb4; "
            "border: 1px solid #26303d; border-radius: 8px; font-size: 14px;"
        )
        self._last_pixmap: QPixmap | None = None

    def set_frame(self, frame: np.ndarray) -> None:
        qimg = bgr_to_qimage(frame)
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._render_scaled()

    def clear_feed(self, message: str | None = None) -> None:
        self._last_pixmap = None
        self.clear()
        self.setText(message or self._placeholder)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._last_pixmap is not None:
            self._render_scaled()

    def _render_scaled(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.setPixmap(scaled)
