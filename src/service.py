"""Shared headless service layer for CLI and FastAPI endpoints."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Callable

import cv2
import numpy as np

from src.camera import record_camera_clip
from src.config import AppConfig
from src.database import FaceDatabase, IdentityRecord
from src.enrollment import EnrollmentResult, FaceEnroller
from src.pipeline import FaceRecognitionPipeline


@dataclass(slots=True)
class RecognitionResult:
    """Outcome of a camera or video recognition/authentication run."""

    success: bool
    name: str | None
    similarity: float
    max_similarity: float
    confirmed_frames: int
    frames_processed: int
    faces_detected: bool
    elapsed_seconds: float
    message: str
    status: str = "authenticated"
    code: str = "AUTHENTICATED"
    identity_id: int | None = None
    threshold: float = 0.38


def _fit_frame_max_dim(frame: np.ndarray, max_dim: int) -> np.ndarray:
    """Downscale oversized frames proportionally so CPU inference stays fast."""
    if max_dim <= 0:
        return frame
    h, w = frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return frame
    scale = float(max_dim) / float(largest)
    new_w = max(64, int(round(w * scale)))
    new_h = max(64, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


class FaceService:
    """Thread-safe headless service orchestrating enrollment, recognition, and DB."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.database = FaceDatabase(self.config)
        self.pipeline = FaceRecognitionPipeline(self.config, self.database)
        self.enroller = FaceEnroller(
            config=self.config,
            detector=self.pipeline.detector,
            recognizer=self.pipeline.recognizer,
            database=self.database,
        )
        self._lock = threading.Lock()

    def list_identities(self) -> list[IdentityRecord]:
        """Return all enrolled identities."""
        return self.database.list_identities()

    def delete_identity(self, name_or_id: str | int) -> bool:
        """Delete an enrolled identity when deletion is enabled."""
        if not self.config.allow_delete:
            raise PermissionError("Identity deletion is currently disabled.")
        with self._lock:
            deleted = self.database.delete_identity(name_or_id)
            if deleted:
                self.pipeline.reload_gallery()
            return deleted

    def enroll_from_video(
        self,
        name: str,
        video_path: str | Path,
        mode: str = "replace",
    ) -> EnrollmentResult:
        """Enroll an identity directly from a video file."""
        clean_name = " ".join(name.strip().split())
        if not clean_name:
            return EnrollmentResult(
                False,
                None,
                0,
                0,
                0,
                0.0,
                "Person name cannot be empty.",
                status="invalid_input",
                code="INVALID_NAME",
            )

        with self._lock:
            res = self.enroller.enroll_from_video(
                person_name=clean_name,
                video_path=video_path,
                mode=mode,
                source_type="video",
            )
            if res.success:
                self.pipeline.reload_gallery()
            return res

    def enroll_from_camera(
        self,
        name: str,
        duration_seconds: float | None = None,
        camera_index: int | None = None,
        mode: str = "replace",
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> EnrollmentResult:
        """Open camera, record video, release camera, and enroll the identity."""
        clean_name = " ".join(name.strip().split())
        if not clean_name:
            return EnrollmentResult(
                False,
                None,
                0,
                0,
                0,
                0.0,
                "Person name cannot be empty.",
                status="invalid_input",
                code="INVALID_NAME",
            )

        with self._lock:
            res = self.enroller.enroll_from_camera(
                person_name=clean_name,
                duration_seconds=duration_seconds,
                camera_index=camera_index,
                mode=mode,
                capture_factory=capture_factory,
            )
            if res.success:
                self.pipeline.reload_gallery()
            return res

    def recognize_from_camera(
        self,
        duration_seconds: float | None = None,
        camera_index: int | None = None,
        capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
    ) -> RecognitionResult:
        """Authenticate via camera recording."""
        t0 = time.perf_counter()
        dur = (
            self.config.auth_record_seconds
            if duration_seconds is None
            else float(duration_seconds)
        )

        with self._lock:
            if self.pipeline.reload_gallery() == 0:
                return RecognitionResult(
                    success=False,
                    name=None,
                    similarity=0.0,
                    max_similarity=0.0,
                    confirmed_frames=0,
                    frames_processed=0,
                    faces_detected=False,
                    elapsed_seconds=time.perf_counter() - t0,
                    message="Authentication failed: No identities enrolled in the database.",
                    status="no_enrolled_identities",
                    code="NO_ENROLLED_IDENTITIES",
                    threshold=self.config.similarity_threshold,
                )

            rec = record_camera_clip(
                config=self.config,
                duration_seconds=dur,
                camera_index=camera_index,
                capture_factory=capture_factory,
            )

            if not rec.success or rec.video_path is None:
                return RecognitionResult(
                    success=False,
                    name=None,
                    similarity=0.0,
                    max_similarity=0.0,
                    confirmed_frames=0,
                    frames_processed=rec.frames_captured,
                    faces_detected=False,
                    elapsed_seconds=time.perf_counter() - t0,
                    message=f"Authentication failed: {rec.message}",
                    status="camera_error",
                    code="CAMERA_ERROR",
                    threshold=self.config.similarity_threshold,
                )

            try:
                res = self._recognize_video_file(rec.video_path, t0=t0)
            finally:
                rec.video_path.unlink(missing_ok=True)

            res.elapsed_seconds = time.perf_counter() - t0
            return res

    def recognize_from_video(self, video_path: str | Path) -> RecognitionResult:
        """Authenticate a person from a recorded video file (e.g. after platform liveness)."""
        t0 = time.perf_counter()
        vpath = Path(video_path)
        if not vpath.exists() or not vpath.is_file():
            return RecognitionResult(
                success=False,
                name=None,
                similarity=0.0,
                max_similarity=0.0,
                confirmed_frames=0,
                frames_processed=0,
                faces_detected=False,
                elapsed_seconds=time.perf_counter() - t0,
                message=f"Video file not found: {vpath}",
                status="video_not_found",
                code="VIDEO_NOT_FOUND",
                threshold=self.config.similarity_threshold,
            )

        with self._lock:
            if self.pipeline.reload_gallery() == 0:
                return RecognitionResult(
                    success=False,
                    name=None,
                    similarity=0.0,
                    max_similarity=0.0,
                    confirmed_frames=0,
                    frames_processed=0,
                    faces_detected=False,
                    elapsed_seconds=time.perf_counter() - t0,
                    message="Authentication failed: No identities enrolled in the database.",
                    status="no_enrolled_identities",
                    code="NO_ENROLLED_IDENTITIES",
                    threshold=self.config.similarity_threshold,
                )

            return self._recognize_video_file(vpath, t0=t0)

    def _recognize_video_file(self, video_path: Path, t0: float) -> RecognitionResult:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return RecognitionResult(
                success=False,
                name=None,
                similarity=0.0,
                max_similarity=0.0,
                confirmed_frames=0,
                frames_processed=0,
                faces_detected=False,
                elapsed_seconds=time.perf_counter() - t0,
                message="Authentication failed: Could not open or decode video file.",
                status="invalid_video",
                code="INVALID_VIDEO",
                threshold=self.config.similarity_threshold,
            )

        self.pipeline.reset_tracking()
        recognized_scores: dict[str, list[float]] = defaultdict(list)
        frames_processed = 0
        faces_detected = False

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames_processed += 1
                proc_frame = _fit_frame_max_dim(frame, self.config.max_inference_dim)
                out = self.pipeline.process_frame(proc_frame)
                if out.faces:
                    faces_detected = True
                for face in out.faces:
                    if face.is_known and face.name != "UNKNOWN":
                        recognized_scores[face.name].append(float(face.similarity))
        finally:
            cap.release()

        if frames_processed == 0:
            return RecognitionResult(
                success=False,
                name=None,
                similarity=0.0,
                max_similarity=0.0,
                confirmed_frames=0,
                frames_processed=0,
                faces_detected=False,
                elapsed_seconds=time.perf_counter() - t0,
                message="Authentication failed: Video contained 0 readable frames.",
                status="invalid_video",
                code="INVALID_VIDEO",
                threshold=self.config.similarity_threshold,
            )

        if recognized_scores:
            best_name, best_sims = max(
                recognized_scores.items(),
                key=lambda item: (len(item[1]), float(np.mean(item[1]))),
            )
            mean_sim = float(np.mean(best_sims))
            max_sim = float(np.max(best_sims))
            rec = self.database.get_identity(best_name)
            return RecognitionResult(
                success=True,
                name=best_name,
                similarity=mean_sim,
                max_similarity=max_sim,
                confirmed_frames=len(best_sims),
                frames_processed=frames_processed,
                faces_detected=True,
                elapsed_seconds=time.perf_counter() - t0,
                message=(
                    f"Authentication successful: Recognized '{best_name}' "
                    f"(similarity={mean_sim:.2f})."
                ),
                status="authenticated",
                code="AUTHENTICATED",
                identity_id=rec.id if rec else None,
                threshold=self.config.similarity_threshold,
            )

        if faces_detected:
            return RecognitionResult(
                success=False,
                name=None,
                similarity=0.0,
                max_similarity=0.0,
                confirmed_frames=0,
                frames_processed=frames_processed,
                faces_detected=True,
                elapsed_seconds=time.perf_counter() - t0,
                message="Authentication failed: Face detected, but identity is UNKNOWN.",
                status="unknown_face",
                code="UNKNOWN_FACE",
                threshold=self.config.similarity_threshold,
            )

        return RecognitionResult(
            success=False,
            name=None,
            similarity=0.0,
            max_similarity=0.0,
            confirmed_frames=0,
            frames_processed=frames_processed,
            faces_detected=False,
            elapsed_seconds=time.perf_counter() - t0,
            message="Authentication failed: No face detected in video.",
            status="no_face_detected",
            code="NO_FACE_DETECTED",
            threshold=self.config.similarity_threshold,
        )
