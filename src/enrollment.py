"""Face enrollment workflows for webcam (5-10s) and video file (~30s)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Callable

import cv2
import numpy as np

from src.config import AppConfig
from src.database import FaceDatabase, IdentityRecord
from src.detector import DetectedFace, YuNetDetector
from src.quality import QualityReport, assess_face_quality
from src.recognizer import SFaceRecognizer


@dataclass(slots=True)
class EnrollmentStepStatus:
    """Progress update emitted during webcam or video enrollment."""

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
    record: IdentityRecord | None
    collected_raw_samples: int
    stored_samples: int
    frames_processed: int
    elapsed_seconds: float
    message: str
    thumbnails: list[np.ndarray] = field(default_factory=list)


class FaceEnroller:
    """Collects representative, quality-filtered embeddings from webcam or video."""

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
            # Allow enrollment only if primary face clearly dominates background faces (>= 2.2x area)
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
        mode: str = "replace",
        progress_cb: Callable[[EnrollmentStepStatus], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> EnrollmentResult:
        """Enroll a person from a local video file (~30s or arbitrary duration)."""
        t0 = time.perf_counter()
        vpath = Path(video_path)
        if not vpath.exists():
            return EnrollmentResult(
                False, None, 0, 0, 0, 0.0, f"Video file not found: {vpath}"
            )

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            return EnrollmentResult(
                False, None, 0, 0, 0, 0.0, f"Could not open video: {vpath}"
            )

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, int(round(fps / max(1.0, self.config.video_enroll_target_fps))))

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
                    )

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                frames_read += 1
                if (frames_read - 1) % stride != 0:
                    continue

                frames_inspected += 1
                face, qual, aligned, emb, msg = self._process_candidate_frame(frame)
                latest_thumb = None
                if emb is not None and qual is not None and aligned is not None:
                    # Online deduplication to avoid storing near-identical consecutive frames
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
            embeddings=embeddings,
            qualities=qualities,
            best_thumb=best_thumb,
            thumbs=thumbs,
            source_type="video",
            mode=mode,
            frames_processed=frames_inspected,
            elapsed=time.perf_counter() - t0,
        )

    def enroll_from_webcam(
        self,
        person_name: str,
        duration_seconds: float = 8.0,
        camera_index: int | None = None,
        mode: str = "replace",
        progress_cb: Callable[[EnrollmentStepStatus], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> EnrollmentResult:
        """Capture 5-10s from webcam and enroll representative quality-checked samples."""
        t0 = time.perf_counter()
        cam_idx = self.config.camera_index if camera_index is None else int(camera_index)
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            return EnrollmentResult(
                False, None, 0, 0, 0, 0.0, f"Cannot open webcam index {cam_idx}."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)

        embeddings: list[np.ndarray] = []
        qualities: list[float] = []
        thumbs: list[np.ndarray] = []
        best_thumb: np.ndarray | None = None
        best_quality = -1.0
        frames_processed = 0
        last_sample_t = -1.0

        try:
            start = time.perf_counter()
            while True:
                if cancel_check and cancel_check():
                    return EnrollmentResult(
                        False,
                        None,
                        len(embeddings),
                        0,
                        frames_processed,
                        time.perf_counter() - t0,
                        "Enrollment cancelled by user.",
                    )

                elapsed = time.perf_counter() - start
                if elapsed >= duration_seconds:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    continue

                frames_processed += 1
                face, qual, aligned, emb, msg = self._process_candidate_frame(frame)
                latest_thumb = None

                # Sample up to ~4 candidate embeddings per second to cover pose variation
                if (
                    emb is not None
                    and qual is not None
                    and aligned is not None
                    and (elapsed - last_sample_t >= 0.22 or len(embeddings) < 2)
                ):
                    is_novel = True
                    if embeddings:
                        sims = np.vstack(embeddings) @ emb
                        if float(np.max(sims)) > 0.975:
                            is_novel = False
                    if is_novel or len(embeddings) < self.config.enroll_min_samples:
                        embeddings.append(emb)
                        qualities.append(qual.quality_score)
                        last_sample_t = elapsed
                        latest_thumb = aligned.copy()
                        if len(thumbs) < 8:
                            thumbs.append(latest_thumb)
                    if qual.quality_score > best_quality:
                        best_quality = qual.quality_score
                        best_thumb = aligned.copy()

                if progress_cb:
                    progress_cb(
                        EnrollmentStepStatus(
                            progress=min(1.0, elapsed / max(duration_seconds, 0.1)),
                            frames_processed=frames_processed,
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
            embeddings=embeddings,
            qualities=qualities,
            best_thumb=best_thumb,
            thumbs=thumbs,
            source_type="webcam",
            mode=mode,
            frames_processed=frames_processed,
            elapsed=time.perf_counter() - t0,
        )

    def _finalize_enrollment(
        self,
        person_name: str,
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
                thumbnails=thumbs,
            )

        emb_mat = np.vstack(embeddings).astype(np.float32)
        qual_arr = np.array(qualities, dtype=np.float32)
        record = self.database.enroll_identity(
            name=person_name,
            embeddings=emb_mat,
            qualities=qual_arr,
            source_type=source_type,
            thumbnail=best_thumb,
            mode=mode,
        )
        return EnrollmentResult(
            success=True,
            record=record,
            collected_raw_samples=len(embeddings),
            stored_samples=record.sample_count,
            frames_processed=frames_processed,
            elapsed_seconds=elapsed,
            message=(
                f"Enrolled '{record.display_name}' with {record.sample_count} "
                f"representative samples (from {len(embeddings)} valid captures)."
            ),
            thumbnails=thumbs,
        )
