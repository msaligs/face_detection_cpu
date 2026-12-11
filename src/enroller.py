"""Modular video face enroller for FastAPI POST /enroll/video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import cv2
import numpy as np

from src.config import AppConfig
from src.database import FaceDatabase, UserAlreadyExistsError, UserRecord
from src.detector import YuNetDetector, resize_for_inference
from src.logger import logger
from src.quality import assess_face_quality
from src.recognizer import BaseFaceRecognizer


app_log = logger["info"]
debug_log = logger["debug"]
error_log = logger["error"]


@dataclass(slots=True)
class VideoEnrollmentResult:
    success: bool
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
        detector: YuNetDetector,
        recognizer: BaseFaceRecognizer,
    ) -> None:
        self.config = config
        self.database = database
        self.detector = detector
        self.recognizer = recognizer

    def enroll_from_video(
        self,
        video_path: str | Path,
        user_id: str,
        hub_id: str,
        full_name: str,
        email: str,
        phone: str,
        status: bool = True,
        mode: str = "create",
    ) -> VideoEnrollmentResult:
        t0 = time.perf_counter()
        clean_user_id = str(user_id).strip()
        clean_mode = (mode or "create").strip().lower()

        if clean_mode == "create" and self.database.get_user(clean_user_id) is not None:
            error_log.error("[ENROLL] Rejected duplicate userId=%s (mode=create)", clean_user_id)
            return VideoEnrollmentResult(
                success=False,
                code="USER_ID_TAKEN",
                message="Another identity already has this userId.",
            )

        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            error_log.error("[ENROLL] Could not open video for userId=%s path=%s", clean_user_id, vpath)
            return VideoEnrollmentResult(
                success=False,
                code="INVALID_VIDEO",
                message="The video could not be read.",
            )

        enroll_cfg = self.config.server.enrollment
        embeddings: list[np.ndarray] = []
        qualities: list[float] = []
        best_thumb: np.ndarray | None = None
        best_quality = -1.0
        frames_read = 0
        frames_inspected = 0
        max_dim = int(self.config.camera.max_inference_dim)

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 1.0 or fps > 100.0:
                fps = 25.0
            stride = max(1, int(round(fps / max(0.5, float(enroll_cfg.target_fps)))))

            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_read += 1
                if (frames_read - 1) % stride != 0:
                    continue

                frames_inspected += 1
                frame = resize_for_inference(frame, max_dim)

                faces = self.detector.detect(frame)
                if not faces:
                    continue
                if len(faces) > 1:
                    a0 = float(faces[0].bbox[2] * faces[0].bbox[3])
                    a1 = float(faces[1].bbox[2] * faces[1].bbox[3])
                    if a0 < 2.2 * a1:
                        continue

                primary = faces[0]
                qual = assess_face_quality(frame, primary, enroll_cfg)
                if not qual.acceptable:
                    debug_log.debug(
                        "[ENROLL] Frame skipped userId=%s reason=%s size=%.0fpx sharp=%.1f bright=%.1f",
                        clean_user_id,
                        qual.reason,
                        qual.face_size,
                        qual.sharpness,
                        qual.brightness,
                    )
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
            error_log.error(
                "[ENROLL] INSUFFICIENT_SAMPLES userId=%s captured=%d min_required=%d inspected=%d",
                clean_user_id,
                len(embeddings),
                enroll_cfg.min_samples,
                frames_inspected,
            )
            return VideoEnrollmentResult(
                success=False,
                code="INSUFFICIENT_SAMPLES",
                message="Too few clear face frames in the video. Record again, facing the camera in good light.",
                collected_samples=len(embeddings),
                frames_inspected=frames_inspected,
                elapsed_seconds=elapsed,
            )

        try:
            rec = self.database.enroll_user(
                user_id=clean_user_id,
                hub_id=hub_id,
                full_name=full_name,
                email=email,
                phone=phone,
                embeddings=np.vstack(embeddings).astype(np.float32),
                qualities=np.array(qualities, dtype=np.float32),
                status=status,
                thumbnail=best_thumb,
                mode=clean_mode,
            )
        except UserAlreadyExistsError:
            error_log.error("[ENROLL] USER_ID_TAKEN userId=%s", clean_user_id)
            return VideoEnrollmentResult(
                success=False,
                code="USER_ID_TAKEN",
                message="Another identity already has this userId.",
                collected_samples=len(embeddings),
                frames_inspected=frames_inspected,
                elapsed_seconds=elapsed,
            )

        app_log.info(
            "[ENROLL] Video enrolled | identity_id=%d userId=%s hubId=%s name=%s samples=%d avg_quality=%.2f elapsed=%.2fs",
            rec.id,
            rec.user_id,
            rec.hub_id,
            rec.full_name,
            rec.sample_count,
            rec.avg_quality,
            elapsed,
        )
        return VideoEnrollmentResult(
            success=True,
            code="ENROLLED",
            message=f"Enrolled '{rec.full_name}' (userId={rec.user_id}).",
            record=rec,
            collected_samples=len(embeddings),
            stored_samples=rec.sample_count,
            frames_inspected=frames_inspected,
            elapsed_seconds=elapsed,
            avg_quality=rec.avg_quality,
        )
