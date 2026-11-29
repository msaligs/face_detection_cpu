"""Face sample quality assessment for enrollment and recognition filtering."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import AppConfig
from src.detector import DetectedFace


@dataclass(slots=True)
class QualityReport:
    """Detailed quality evaluation for a candidate face sample."""

    acceptable: bool
    quality_score: float
    sharpness: float
    brightness: float
    face_size: float
    reason: str


def assess_face_quality(
    frame: np.ndarray,
    face: DetectedFace,
    aligned_face: np.ndarray | None,
    config: AppConfig,
) -> QualityReport:
    """Evaluate face size, detection confidence, pose sanity, sharpness, and brightness."""
    h, w = frame.shape[:2]
    x, y, bw, bh = face.bbox
    face_size = float(min(bw, bh))

    if face.score < config.enroll_min_det_score:
        return QualityReport(
            acceptable=False,
            quality_score=0.0,
            sharpness=0.0,
            brightness=0.0,
            face_size=face_size,
            reason=f"Low detection confidence ({face.score:.2f})",
        )

    if face_size < config.enroll_min_face_size:
        return QualityReport(
            acceptable=False,
            quality_score=0.1,
            sharpness=0.0,
            brightness=0.0,
            face_size=face_size,
            reason="Move closer (face too small)",
        )

    # Landmark sanity: eyes & mouth within frame, reasonable inter-ocular geometry
    lm = face.landmarks
    margin = 4.0
    if (
        np.any(lm[:, 0] < margin)
        or np.any(lm[:, 0] > w - margin)
        or np.any(lm[:, 1] < margin)
        or np.any(lm[:, 1] > h - margin)
    ):
        return QualityReport(
            acceptable=False,
            quality_score=0.1,
            sharpness=0.0,
            brightness=0.0,
            face_size=face_size,
            reason="Keep full face inside frame",
        )

    right_eye, left_eye, nose = lm[0], lm[1], lm[2]
    eye_dx = float(abs(left_eye[0] - right_eye[0]))
    eye_dy = float(abs(left_eye[1] - right_eye[1]))
    eye_dist = float(np.hypot(eye_dx, eye_dy))
    if eye_dist < 16.0 or (eye_dy / (eye_dx + 1e-6)) > 0.65:
        return QualityReport(
            acceptable=False,
            quality_score=0.15,
            sharpness=0.0,
            brightness=0.0,
            face_size=face_size,
            reason="Face tilted or too small",
        )

    # Check extreme yaw: nose should not be far outside eye span
    eye_min_x = min(right_eye[0], left_eye[0]) - 0.35 * eye_dist
    eye_max_x = max(right_eye[0], left_eye[0]) + 0.35 * eye_dist
    if nose[0] < eye_min_x or nose[0] > eye_max_x:
        return QualityReport(
            acceptable=False,
            quality_score=0.2,
            sharpness=0.0,
            brightness=0.0,
            face_size=face_size,
            reason="Look more directly toward camera",
        )

    if aligned_face is not None and aligned_face.size > 0:
        patch = aligned_face
    else:
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(w, int(x + bw))
        y2 = min(h, int(y + bh))
        patch = frame[y1:y2, x1:x2]

    if patch.size == 0:
        return QualityReport(False, 0.0, 0.0, 0.0, face_size, "Invalid crop")

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    if brightness < config.enroll_min_brightness:
        return QualityReport(
            acceptable=False,
            quality_score=0.2,
            sharpness=sharpness,
            brightness=brightness,
            face_size=face_size,
            reason="Too dark — improve lighting",
        )
    if brightness > config.enroll_max_brightness:
        return QualityReport(
            acceptable=False,
            quality_score=0.2,
            sharpness=sharpness,
            brightness=brightness,
            face_size=face_size,
            reason="Overexposed — reduce glare",
        )
    if sharpness < config.enroll_min_sharpness:
        return QualityReport(
            acceptable=False,
            quality_score=0.25,
            sharpness=sharpness,
            brightness=brightness,
            face_size=face_size,
            reason="Blurry frame — hold steady",
        )

    # Composite quality score in [0, 1]
    size_norm = float(np.clip((face_size - config.enroll_min_face_size) / 120.0, 0.0, 1.0))
    sharp_norm = float(np.clip((sharpness - config.enroll_min_sharpness) / 250.0, 0.0, 1.0))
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
