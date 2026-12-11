"""CPU-optimized face quality assessment before running embedding inference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import EnrollmentConfig, QualityConfig
from src.detector import DetectedFace


@dataclass(slots=True)
class QualityReport:
    """Quality check result for a detected face."""

    acceptable: bool
    quality_score: float
    sharpness: float
    brightness: float
    face_size: float
    reason: str


def assess_face_quality(
    frame: np.ndarray,
    face: DetectedFace,
    config: QualityConfig | EnrollmentConfig,
) -> QualityReport:
    """Check detection confidence, face size, landmarks, pose, brightness, and sharpness."""
    h, w = frame.shape[:2]
    x, y, bw, bh = face.bbox
    face_size = float(min(bw, bh))

    if face.score < config.min_det_score:
        return QualityReport(False, 0.0, 0.0, 0.0, face_size, "Low detection confidence")

    if face_size < config.min_face_size:
        return QualityReport(False, 0.1, 0.0, 0.0, face_size, "Face too small")

    lm = face.landmarks
    margin = 2.0
    if (
        np.any(lm[:, 0] < margin)
        or np.any(lm[:, 0] > w - margin)
        or np.any(lm[:, 1] < margin)
        or np.any(lm[:, 1] > h - margin)
    ):
        return QualityReport(False, 0.1, 0.0, 0.0, face_size, "Face clipped at edge")

    if isinstance(config, QualityConfig) and config.check_pose:
        right_eye, left_eye, nose = lm[0], lm[1], lm[2]
        eye_dx = float(abs(left_eye[0] - right_eye[0]))
        eye_dy = float(abs(left_eye[1] - right_eye[1]))
        eye_dist = float(np.hypot(eye_dx, eye_dy))
        if eye_dist < 12.0 or (eye_dy / (eye_dx + 1e-6)) > 0.70:
            return QualityReport(False, 0.15, 0.0, 0.0, face_size, "Face tilted")
        eye_min_x = min(right_eye[0], left_eye[0]) - 0.40 * eye_dist
        eye_max_x = max(right_eye[0], left_eye[0]) + 0.40 * eye_dist
        if nose[0] < eye_min_x or nose[0] > eye_max_x:
            return QualityReport(False, 0.2, 0.0, 0.0, face_size, "Extreme head yaw")

    # Convert only the small face crop to grayscale (avoids full-frame conversion)
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w, int(x + bw))
    y2 = min(h, int(y + bh))
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return QualityReport(False, 0.0, 0.0, 0.0, face_size, "Invalid crop")

    gray_patch = patch if patch.ndim == 2 else cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray_patch, cv2.CV_64F).var())
    brightness = float(gray_patch.mean())
    contrast = float(gray_patch.std())

    if brightness < config.min_brightness:
        return QualityReport(False, 0.2, sharpness, brightness, face_size, "Too dark")
    if brightness > config.max_brightness:
        return QualityReport(False, 0.2, sharpness, brightness, face_size, "Overexposed")
    if sharpness < config.min_sharpness:
        return QualityReport(False, 0.25, sharpness, brightness, face_size, "Blurry face")

    size_norm = float(np.clip((face_size - config.min_face_size) / 120.0, 0.0, 1.0))
    sharp_norm = float(np.clip((sharpness - config.min_sharpness) / 250.0, 0.0, 1.0))
    bright_norm = 1.0 - min(1.0, abs(brightness - 128.0) / 100.0)
    contrast_norm = float(np.clip(contrast / 60.0, 0.0, 1.0))
    score = (
        0.30 * float(np.clip(face.score, 0.0, 1.0))
        + 0.25 * size_norm
        + 0.25 * sharp_norm
        + 0.10 * bright_norm
        + 0.10 * contrast_norm
    )
    return QualityReport(
        acceptable=True,
        quality_score=float(np.clip(score, 0.0, 1.0)),
        sharpness=sharpness,
        brightness=brightness,
        face_size=face_size,
        reason="Good sample",
    )
