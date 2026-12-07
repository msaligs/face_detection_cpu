"""Region-of-Interest (ROI) filtering for face detections."""

from __future__ import annotations

import numpy as np

from src.config import ROIConfig
from src.detector import DetectedFace


class ROIFilter:
    """Filters detected faces so only people inside the configured ROI are processed."""

    def __init__(self, config: ROIConfig) -> None:
        self.config = config

    def resolve_bounds(self, frame_width: int, frame_height: int) -> tuple[float, float, float, float]:
        """Return pixel coordinates (x1, y1, x2, y2) of the ROI for the given frame size."""
        w = float(max(1, frame_width))
        h = float(max(1, frame_height))
        if not self.config.enabled:
            return (0.0, 0.0, w, h)

        if self.config.normalized:
            x1 = float(np.clip(self.config.x1, 0.0, 1.0)) * w
            y1 = float(np.clip(self.config.y1, 0.0, 1.0)) * h
            x2 = float(np.clip(self.config.x2, 0.0, 1.0)) * w
            y2 = float(np.clip(self.config.y2, 0.0, 1.0)) * h
        else:
            x1 = float(np.clip(self.config.x1, 0.0, w))
            y1 = float(np.clip(self.config.y1, 0.0, h))
            x2 = float(np.clip(self.config.x2, 0.0, w))
            y2 = float(np.clip(self.config.y2, 0.0, h))

        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return (x1, y1, x2, y2)

    def contains_bbox(
        self,
        bbox: np.ndarray | tuple[float, float, float, float],
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """Check whether a [x, y, w, h] bounding box lies inside the ROI."""
        if not self.config.enabled:
            return True

        rx1, ry1, rx2, ry2 = self.resolve_bounds(frame_width, frame_height)
        if rx2 <= rx1 or ry2 <= ry1:
            return False

        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if self.config.match_mode == "overlap":
            ix1 = max(bx, rx1)
            iy1 = max(by, ry1)
            ix2 = min(bx + bw, rx2)
            iy2 = min(by + bh, ry2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area = max(1.0, bw * bh)
            return (inter / area) >= float(self.config.min_overlap)

        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        return (rx1 <= cx <= rx2) and (ry1 <= cy <= ry2)

    def filter_detections(
        self,
        detections: list[DetectedFace],
        frame_width: int,
        frame_height: int,
    ) -> list[DetectedFace]:
        """Return only detections that fall inside the configured ROI."""
        if not self.config.enabled or not detections:
            return detections
        return [d for d in detections if self.contains_bbox(d.bbox, frame_width, frame_height)]
