"""CPU-only YuNet face detector wrapper using OpenCV DNN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading

import cv2
import numpy as np


@dataclass(slots=True)
class DetectedFace:
    """Single detected face with bounding box, 5 landmarks, confidence, and raw YuNet row."""

    bbox: np.ndarray  # float32 [x, y, w, h] in original frame coordinates
    landmarks: np.ndarray  # float32 (5, 2): right_eye, left_eye, nose, right_mouth, left_mouth
    score: float
    raw_row: np.ndarray  # float32 (15,) scaled to original frame coordinates


def resize_for_inference(frame: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale frame proportionally when largest dimension exceeds max_dim."""
    if max_dim <= 0:
        return frame
    h, w = frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return frame
    scale = float(max_dim) / float(largest)
    return cv2.resize(
        frame,
        (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


class YuNetDetector:
    """Thread-safe wrapper around cv2.FaceDetectorYN forced to CPU execution."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: tuple[int, int] = (640, 480),
        conf_threshold: float = 0.75,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
        input_scale: float = 1.0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YuNet model not found: {self.model_path}")

        self.input_scale = float(np.clip(input_scale, 0.25, 1.0))
        self._current_input_size = input_size
        self._lock = threading.Lock()
        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=input_size,
            score_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU,
        )

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        """Detect faces in a BGR frame and return coordinates in original frame space."""
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        if self.input_scale < 0.999:
            det_w = max(64, int(round(w * self.input_scale)))
            det_h = max(64, int(round(h * self.input_scale)))
            det_img = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            scale_x = w / float(det_w)
            scale_y = h / float(det_h)
        else:
            det_w, det_h = w, h
            det_img = frame
            scale_x = 1.0
            scale_y = 1.0

        with self._lock:
            if (det_w, det_h) != self._current_input_size:
                self._detector.setInputSize((det_w, det_h))
                self._current_input_size = (det_w, det_h)

            _, raw_faces = self._detector.detect(det_img)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        for row in raw_faces:
            scaled = row.astype(np.float32, copy=True)
            if scale_x != 1.0 or scale_y != 1.0:
                scaled[0] *= scale_x
                scaled[1] *= scale_y
                scaled[2] *= scale_x
                scaled[3] *= scale_y
                scaled[4:14:2] *= scale_x
                scaled[5:14:2] *= scale_y

            # Clamp box within image boundaries
            x, y, bw, bh = scaled[0:4]
            x1 = float(np.clip(x, 0.0, max(0.0, w - 1.0)))
            y1 = float(np.clip(y, 0.0, max(0.0, h - 1.0)))
            x2 = float(np.clip(x + bw, x1 + 1.0, float(w)))
            y2 = float(np.clip(y + bh, y1 + 1.0, float(h)))
            bbox = np.array([x1, y1, x2 - x1, y2 - y1], dtype=np.float32)

            landmarks = scaled[4:14].reshape(5, 2).copy()
            score = float(scaled[14])
            results.append(
                DetectedFace(
                    bbox=bbox,
                    landmarks=landmarks,
                    score=score,
                    raw_row=scaled,
                )
            )

        # Largest/highest-confidence faces first for deterministic ordering
        results.sort(key=lambda f: f.bbox[2] * f.bbox[3], reverse=True)
        return results
