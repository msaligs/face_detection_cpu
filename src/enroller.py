"""Simple, modular video face enroller for FastAPI POST /enroll/video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from src.config import AppConfig, EnrollmentConfig
from src.database import FaceDatabase, UserRecord
from src.detector import DetectedFace, YuNetDetector
from src.logger import logger
from src.quality import QualityReport
from src.recognizer import BaseFaceRecognizer, create_recognizer


app_log = logger["info"]


def assess_enrollment_quality(
    frame: np.ndarray,
    face: DetectedFace,
    cfg: EnrollmentConfig,
) -> QualityReport:
    """Basic quality filter (confidence, face size, bounds, brightness, sharpness)."""
    h, w = frame.shape[:2]
    x, y, bw, bh = face.bbox
    face_size = float(min(bw, bh))

    if face.score < cfg.min_det_score:
        return QualityReport(False, 0.0, 0.0, 0.0, face_size, "Low detection confidence")

    if face_size < cfg.min_face_size:
        return QualityReport(False, 0.1, 0.0, 0.0, face_size, "Face too small")

    lm = face.landmarks
    margin = 3.0
    if (
        np.any(lm[:, 0] < margin)
        or np.any(lm[:, 0] > w - margin)
        or np.any(lm[:, 1] < margin)
        or np.any(lm[:, 1] > h - margin)
    ):
        return QualityReport(False, 0.1, 0.0, 0.0, face_size, "Face clipped at edge")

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

    if brightness < cfg.min_brightness:
        return QualityReport(False, 0.2, sharpness, brightness, face_size, "Too dark")
    if brightness > cfg.max_brightness:
        return QualityReport(False, 0.2, sharpness, brightness, face_size, "Overexposed")
    if sharpness < cfg.min_sharpness:
        return QualityReport(False, 0.25, sharpness, brightness, face_size, "Blurry frame")

    size_norm = float(np.clip((face_size - cfg.min_face_size) / 120.0, 0.0, 1.0))
    sharp_norm = float(np.clip((sharpness - cfg.min_sharpness) / 250.0, 0.0, 1.0))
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


@dataclass(slots=True)
class VideoEnrollmentResult:
    success: bool
    status: str
    code: str
    message: str
    record: UserRecord | None = None
    collected_samples: int = 0
    stored_samples: int = 0
    frames_inspected: int = 0
    elapsed_seconds: float = 0.0
    avg_quality: float = 0.0


class VideoEnroller:
    """Extracts representative face embeddings from an uploaded video file."""

    def __init__(
        self,
        config: AppConfig,
        database: FaceDatabase,
        detector: YuNetDetector | None = None,
        recognizer: BaseFaceRecognizer | None = None,
    ) -> None:
        self.config = config
        self.database = database
        # Dedicated CPU detector/recognizer instances keep enrollment isolated from RTSP loop
        self.detector = detector or YuNetDetector(
            model_path=config.paths.yunet_model,
            input_size=(640, 480),
            conf_threshold=config.detection.conf_threshold,
            nms_threshold=config.detection.nms_threshold,
            top_k=config.detection.top_k,
            input_scale=config.detection.input_scale,
        )
        self.recognizer = recognizer or create_recognizer(
            architecture=config.recognition.architecture,
            model_path=config.recognition.model_path or config.paths.sface_model,
            embedding_dim=config.recognition.embedding_dim,
        )

    def enroll_from_video(
        self,
        video_path: str | Path,
        full_name: str,
        user_id: int | None = None,
        email: str = "",
        phone: str = "",
        status: bool = True,
        face_status: bool = True,
        mode: str = "replace",
    ) -> VideoEnrollmentResult:
        t0 = time.perf_counter()
        vpath = Path(video_path)
        if not vpath.exists() or not vpath.is_file():
            return VideoEnrollmentResult(
                False, "video_not_found", "VIDEO_NOT_FOUND", f"Video file not found: {vpath}"
            )

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            return VideoEnrollmentResult(
                False, "invalid_video", "INVALID_VIDEO", f"Could not decode video: {vpath}"
            )

        enroll_cfg = self.config.server.enrollment
        embeddings: list[np.ndarray] = []
        qualities: list[float] = []
        best_thumb: np.ndarray | None = None
        best_quality = -1.0
        frames_read = 0
        frames_inspected = 0

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            stride = max(1, int(round(fps / max(0.5, float(enroll_cfg.target_fps)))))
            max_dim = int(self.config.camera.max_inference_dim)

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_read += 1
                if (frames_read - 1) % stride != 0:
                    continue

                frames_inspected += 1
                if max_dim > 0:
                    h, w = frame.shape[:2]
                    if max(h, w) > max_dim:
                        scale = float(max_dim) / float(max(h, w))
                        frame = cv2.resize(
                            frame,
                            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                            interpolation=cv2.INTER_AREA,
                        )

                faces = self.detector.detect(frame)
                if not faces:
                    continue
                if len(faces) > 1:
                    a0 = float(faces[0].bbox[2] * faces[0].bbox[3])
                    a1 = float(faces[1].bbox[2] * faces[1].bbox[3])
                    if a0 < 2.2 * a1:
                        continue

                primary = faces[0]
                qual = assess_enrollment_quality(frame, primary, enroll_cfg)
                if not qual.acceptable:
                    continue

                aligned, emb = self.recognizer.extract_embedding(frame, primary.raw_row)
                is_novel = True
                if embeddings:
                    sims = np.vstack(embeddings) @ emb
                    if float(np.max(sims)) > 0.98:
                        is_novel = False

                if is_novel or len(embeddings) < enroll_cfg.min_samples:
                    embeddings.append(emb)
                    qualities.append(qual.quality_score)

                if qual.quality_score > best_quality:
                    best_quality = qual.quality_score
                    best_thumb = aligned.copy()
        finally:
            cap.release()

        elapsed = time.perf_counter() - t0
        if len(embeddings) < enroll_cfg.min_samples:
            return VideoEnrollmentResult(
                success=False,
                status="insufficient_samples",
                code="INSUFFICIENT_SAMPLES",
                message=(
                    f"Only {len(embeddings)} valid face sample(s) captured "
                    f"(minimum {enroll_cfg.min_samples} required)."
                ),
                collected_samples=len(embeddings),
                frames_inspected=frames_inspected,
                elapsed_seconds=elapsed,
            )

        rec = self.database.enroll_user(
            full_name=full_name,
            embeddings=np.vstack(embeddings).astype(np.float32),
            qualities=np.array(qualities, dtype=np.float32),
            user_id=user_id,
            email=email,
            phone=phone,
            status=status,
            face_status=face_status,
            source_type="video",
            thumbnail=best_thumb,
            mode=mode,
        )
        app_log.info(
            f"[ENROLL] Video enrolled | user_id={rec.id} name={rec.fullName} "
            f"samples={rec.sample_count} (from {len(embeddings)}) avg_quality={rec.avg_quality:.2f} elapsed={elapsed:.2f}s"
        )
        return VideoEnrollmentResult(
            success=True,
            status="enrolled",
            code="ENROLLED",
            message=f"Enrolled '{rec.fullName}' (user_id={rec.id}) with {rec.sample_count} samples.",
            record=rec,
            collected_samples=len(embeddings),
            stored_samples=rec.sample_count,
            frames_inspected=frames_inspected,
            elapsed_seconds=elapsed,
            avg_quality=rec.avg_quality,
        )
