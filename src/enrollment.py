"""Headless face enrollment workflows for camera recording and local video files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

from src.camera import record_camera_clip
from src.config import AppConfig
from src.database import FaceDatabase, UserRecord
from src.detector import DetectedFace, YuNetDetector
from src.quality import QualityReport, assess_face_quality
from src.recognizer import SFaceRecognizer


@dataclass(slots=True)
class EnrollmentStepStatus:
    """Progress update emitted during camera or video enrollment."""

    progress: float  # 0.0 .. 1.0
    frames_processed: int
    accepted_count: int
    status_message: str
    frame: np.ndarray | None = None
    face: DetectedFace | None = None
    quality: QualityReport | None = None
    latest_thumbnail: np.ndarray | None = None


@dataclass(slots=True)
class EnrollmentResult:
    """Final outcome of an enrollment session."""

    success: bool
    record: UserRecord | None
    collected_raw_samples: int
    stored_samples: int
    frames_processed: int
    elapsed_seconds: float
    message: str
    status: str = "enrolled"
    code: str = "ENROLLED"
    matched_existing: bool = False
    kept_existing: bool = False
    confidence: float = 0.0
    previous_confidence: float | None = None
    thumbnails: list[np.ndarray] = field(default_factory=list)


class FaceEnroller:
    """Collects representative, quality-filtered embeddings from camera or video."""

    def __init__(
        self,
        config: AppConfig,
        detector: YuNetDetector,
        recognizer: SFaceRecognizer,
        database: FaceDatabase,
    ) -> None:
        self.config = config
        self.detector = detector
        self.recognizer = recognizer
        self.database = database

    def _process_candidate_frame(
        self, frame: np.ndarray
    ) -> tuple[
        DetectedFace | None,
        QualityReport | None,
        np.ndarray | None,
        np.ndarray | None,
        str,
    ]:
        faces = self.detector.detect(frame)
        if not faces:
            return None, None, None, None, "No face detected — face the camera"

        if len(faces) > 1:
            a0 = float(faces[0].bbox[2] * faces[0].bbox[3])
            a1 = float(faces[1].bbox[2] * faces[1].bbox[3])
            if a0 < 2.2 * a1:
                return (
                    faces[0],
                    None,
                    None,
                    None,
                    "Multiple faces in frame — ensure only target person is visible",
                )

        primary = faces[0]
        aligned = self.recognizer.align_crop(frame, primary.raw_row)
        quality = assess_face_quality(frame, primary, aligned, self.config)
        if not quality.acceptable:
            return primary, quality, aligned, None, quality.reason

        emb = self.recognizer.extract_embedding_from_aligned(aligned)
        return primary, quality, aligned, emb, "Captured good sample"

    def enroll_from_video(
        self,
        person_name: str,
        video_path: str | Path,
        email: str = "",
        phone: str = "",
        status: bool = True,
        faceStatus: bool = True,
        mode: str = "replace",
        progress_cb: Callable[[EnrollmentStepStatus], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        source_type: str = "video",
    ) -> EnrollmentResult:
        """Enroll a user from a local video file."""
        t0 = time.perf_counter()
        vpath = Path(video_path)
        if not vpath.exists():
            return EnrollmentResult(
                False,
                None,
                0,
                0,
                0,
                0.0,
                f"Video file not found: {vpath}",
                status="video_not_found",
                code="VIDEO_NOT_FOUND",
            )

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            return EnrollmentResult(
                False,
                None,
                0,
                0,
                0,
                0.0,
                f"Could not open video: {vpath}",
                status="invalid_video",
                code="INVALID_VIDEO",
            )

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(
                1, int(round(fps / max(1.0, self.config.video_enroll_target_fps)))
            )

            embeddings: list[np.ndarray] = []
            qualities: list[float] = []
            thumbs: list[np.ndarray] = []
            best_thumb: np.ndarray | None = None
            best_quality = -1.0
            frames_read = 0
            frames_inspected = 0

            while True:
                if cancel_check and cancel_check():
                    return EnrollmentResult(
                        False,
                        None,
                        len(embeddings),
                        0,
                        frames_inspected,
                        time.perf_counter() - t0,
                        "Enrollment cancelled by user.",
                        status="cancelled",
                        code="CANCELLED",
                    )

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                frames_read += 1
                if (frames_read - 1) % stride != 0:
                    continue

                frames_inspected += 1
                h, w = frame.shape[:2]
                max_dim = self.config.max_inference_dim
                if max_dim > 0 and max(h, w) > max_dim:
                    scale = float(max_dim) / float(max(h, w))
                    frame = cv2.resize(
                        frame,
                        (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                face, qual, aligned, emb, msg = self._process_candidate_frame(frame)
                latest_thumb = None
                if emb is not None and qual is not None and aligned is not None:
                    is_novel = True
                    if embeddings:
                        sims = np.vstack(embeddings) @ emb
                        if float(np.max(sims)) > 0.98:
                            is_novel = False
                    if is_novel or len(embeddings) < self.config.enroll_min_samples:
                        embeddings.append(emb)
                        qualities.append(qual.quality_score)
                        latest_thumb = aligned.copy()
                        if len(thumbs) < 8:
                            thumbs.append(latest_thumb)
                    if qual.quality_score > best_quality:
                        best_quality = qual.quality_score
                        best_thumb = aligned.copy()

                if progress_cb:
                    prog = (
                        min(1.0, frames_read / float(total_frames))
                        if total_frames > 0
                        else min(0.95, frames_inspected / 120.0)
                    )
                    progress_cb(
                        EnrollmentStepStatus(
                            progress=prog,
                            frames_processed=frames_inspected,
                            accepted_count=len(embeddings),
                            status_message=msg,
                            frame=frame,
                            face=face,
                            quality=qual,
                            latest_thumbnail=latest_thumb,
                        )
                    )
        finally:
            cap.release()

        return self._finalize_enrollment(
            person_name=person_name,
            email=email,
            phone=phone,
            status=status,
            faceStatus=faceStatus,
            embeddings=embeddings,
            qualities=qualities,
            best_thumb=best_thumb,
            thumbs=thumbs,
            source_type=source_type,
            mode=mode,
            frames_processed=frames_inspected,
            elapsed=time.perf_counter() - t0,
        )

    def enroll_from_camera(
        self,
        person_name: str,
        email: str = "",
        phone: str = "",
        status: bool = True,
        faceStatus: bool = True,
        duration_seconds: float | None = None,
        camera_index: int | None = None,
        mode: str = "replace",
        progress_cb: Callable[[EnrollmentStepStatus], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> EnrollmentResult:
        """Open camera headlessly, record video clip, release camera, and enroll."""
        dur = (
            self.config.webcam_enroll_seconds
            if duration_seconds is None
            else float(duration_seconds)
        )
        t0 = time.perf_counter()

        rec = record_camera_clip(
            config=self.config,
            duration_seconds=dur,
            camera_index=camera_index,
            cancel_check=cancel_check,
            capture_factory=capture_factory,
        )

        if not rec.success or rec.video_path is None:
            return EnrollmentResult(
                success=False,
                record=None,
                collected_raw_samples=0,
                stored_samples=0,
                frames_processed=rec.frames_captured,
                elapsed_seconds=time.perf_counter() - t0,
                message=rec.message,
                status="camera_error",
                code="CAMERA_ERROR",
            )

        try:
            res = self.enroll_from_video(
                person_name=person_name,
                video_path=rec.video_path,
                email=email,
                phone=phone,
                status=status,
                faceStatus=faceStatus,
                mode=mode,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                source_type="camera",
            )
        finally:
            rec.video_path.unlink(missing_ok=True)

        res.elapsed_seconds = time.perf_counter() - t0
        return res

    def enroll_from_webcam(
        self,
        person_name: str,
        email: str = "",
        phone: str = "",
        status: bool = True,
        faceStatus: bool = True,
        duration_seconds: float | None = None,
        camera_index: int | None = None,
        mode: str = "replace",
        progress_cb: Callable[[EnrollmentStepStatus], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> EnrollmentResult:
        """Backward-compatible alias for enroll_from_camera."""
        return self.enroll_from_camera(
            person_name=person_name,
            email=email,
            phone=phone,
            status=status,
            faceStatus=faceStatus,
            duration_seconds=duration_seconds,
            camera_index=camera_index,
            mode=mode,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
            capture_factory=capture_factory,
        )

    def _finalize_enrollment(
        self,
        person_name: str,
        email: str,
        phone: str,
        status: bool,
        faceStatus: bool,
        embeddings: list[np.ndarray],
        qualities: list[float],
        best_thumb: np.ndarray | None,
        thumbs: list[np.ndarray],
        source_type: str,
        mode: str,
        frames_processed: int,
        elapsed: float,
    ) -> EnrollmentResult:
        if len(embeddings) < self.config.enroll_min_samples:
            return EnrollmentResult(
                success=False,
                record=None,
                collected_raw_samples=len(embeddings),
                stored_samples=0,
                frames_processed=frames_processed,
                elapsed_seconds=elapsed,
                message=(
                    f"Only {len(embeddings)} valid face sample(s) captured "
                    f"(minimum {self.config.enroll_min_samples} required). "
                    "Ensure good lighting and a clear front-facing view."
                ),
                status="insufficient_samples",
                code="INSUFFICIENT_SAMPLES",
                thumbnails=thumbs,
            )

        emb_mat = np.vstack(embeddings).astype(np.float32)
        qual_arr = np.array(qualities, dtype=np.float32)
        outcome = self.database.enroll_user(
            fullName=person_name,
            email=email,
            phone=phone,
            embeddings=emb_mat,
            qualities=qual_arr,
            source_type=source_type,
            status=status,
            faceStatus=faceStatus,
            thumbnail=best_thumb,
            mode=mode,
        )
        rec = outcome.record

        if outcome.matched_existing and outcome.previous_confidence is not None:
            if outcome.replaced_embeddings:
                res_status = "updated_higher_confidence"
                res_code = "UPDATED_HIGHER_CONFIDENCE"
                msg = (
                    f"Existing embedding matched '{rec.fullName}'. "
                    f"Replaced with higher-confidence samples "
                    f"({outcome.new_confidence:.3f} > {outcome.previous_confidence:.3f}) "
                    "and updated timestamp."
                )
            else:
                res_status = "kept_existing_higher_confidence"
                res_code = "KEPT_EXISTING_HIGHER_CONFIDENCE"
                msg = (
                    f"Existing embedding matched '{rec.fullName}'. "
                    f"Kept existing higher-confidence samples "
                    f"({outcome.previous_confidence:.3f} >= {outcome.new_confidence:.3f}) "
                    "and updated timestamp."
                )
        else:
            res_status = "enrolled"
            res_code = "ENROLLED"
            msg = (
                f"Enrolled '{rec.fullName}' with {rec.sample_count} "
                f"representative samples (from {len(embeddings)} valid captures)."
            )

        return EnrollmentResult(
            success=True,
            record=rec,
            collected_raw_samples=len(embeddings),
            stored_samples=rec.sample_count,
            frames_processed=frames_processed,
            elapsed_seconds=elapsed,
            message=msg,
            status=res_status,
            code=res_code,
            matched_existing=outcome.matched_existing,
            kept_existing=not outcome.replaced_embeddings,
            confidence=outcome.new_confidence,
            previous_confidence=outcome.previous_confidence,
            thumbnails=thumbs,
        )
