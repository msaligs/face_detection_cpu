"""Real-time face recognition pipeline combining detection, tracking, and stabilization."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
import time

import cv2
import numpy as np
import psutil

from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.recognizer import GalleryMatcher, SFaceRecognizer
from src.tracker import FaceTrack, MultiFaceTracker


@dataclass(slots=True)
class RecognizedFaceOutput:
    """Display-ready face output for one tracked face on the current frame."""

    track_id: int
    bbox: tuple[int, int, int, int]
    name: str
    similarity: float
    is_known: bool
    det_score: float


@dataclass(slots=True)
class PipelineMetrics:
    """Rolling real-time performance & resource usage metrics."""

    fps: float
    frame_time_ms: float
    detect_latency_ms: float
    recognize_latency_ms: float
    track_latency_ms: float
    cpu_percent: float
    ram_mb: float
    active_faces: int
    enrolled_identities: int


@dataclass(slots=True)
class FrameResult:
    """Output of processing a single video/webcam frame."""

    annotated_frame: np.ndarray
    faces: list[RecognizedFaceOutput]
    metrics: PipelineMetrics
    ran_detection: bool
    ran_recognition: bool


class FaceRecognitionPipeline:
    """Orchestrates CPU-only YuNet + LK tracking + SFace + temporal stabilization."""

    def __init__(self, config: AppConfig, database: FaceDatabase | None = None) -> None:
        self.config = config
        self.database = database or FaceDatabase(config)
        self.detector = YuNetDetector(
            model_path=config.yunet_model_path,
            input_size=(config.frame_width, config.frame_height),
            conf_threshold=config.det_conf_threshold,
            nms_threshold=config.det_nms_threshold,
            top_k=config.det_top_k,
            input_scale=config.det_input_scale,
        )
        self.recognizer = SFaceRecognizer(model_path=config.sface_model_path)
        self.matcher = GalleryMatcher(self.database.load_gallery())
        self.tracker = MultiFaceTracker(
            iou_threshold=config.iou_match_threshold,
            max_missed=config.track_max_missed,
            stabilizer_window=config.stabilizer_window,
            confirm_frames=config.confirm_frames,
            hysteresis_margin=config.hysteresis_margin,
        )

        self._frame_idx = 0
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(interval=None)
        self._last_sys_poll = 0.0
        self._cached_cpu = 0.0
        self._cached_ram_mb = 0.0

        self._frame_times: deque[float] = deque(maxlen=30)
        self._det_times: deque[float] = deque(maxlen=20)
        self._rec_times: deque[float] = deque(maxlen=20)
        self._trk_times: deque[float] = deque(maxlen=30)

    def reload_gallery(self) -> int:
        """Reload enrolled identities from disk/SQLite into vectorized matcher."""
        gallery = self.database.load_gallery()
        self.matcher.update_gallery(gallery)
        return self.matcher.identity_count

    def reset_tracking(self) -> None:
        self.tracker.reset()
        self._frame_idx = 0

    def process_frame(
        self, frame: np.ndarray, draw_overlay: bool = True
    ) -> FrameResult:
        """Process one BGR frame and return recognized faces + performance telemetry."""
        t_start = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ran_detection = (self._frame_idx % max(1, self.config.detect_interval)) == 0
        ran_recognition = False
        det_ms = 0.0
        rec_ms = 0.0
        trk_ms = 0.0

        if ran_detection:
            t_det0 = time.perf_counter()
            detections = self.detector.detect(frame)
            det_ms = (time.perf_counter() - t_det0) * 1000.0
            self._det_times.append(det_ms)

            t_trk0 = time.perf_counter()
            tracks = self.tracker.update_with_detections(gray, detections)
            trk_ms = (time.perf_counter() - t_trk0) * 1000.0
            self._trk_times.append(trk_ms)

            t_rec0 = time.perf_counter()
            for tr in tracks:
                if tr.missed_detections > 0:
                    continue
                if tr.needs_embedding(self.config.re_embed_interval):
                    ran_recognition = True
                    _, emb = self.recognizer.extract_embedding(frame, tr.raw_row)
                    raw_match = self.matcher.match(
                        emb,
                        threshold=self.config.similarity_threshold,
                        top_k=self.config.top_k_embeddings,
                        margin=self.config.margin_threshold,
                    )
                    tr.last_match = raw_match
                    tr.frames_since_embed = 0
                    tr.last_embed_box_size = float(min(tr.bbox[2], tr.bbox[3]))
                    name, sim, is_known = tr.stabilizer.update(
                        raw_match, self.config.similarity_threshold
                    )
                    tr.confirmed_name = name
                    tr.confirmed_similarity = sim
                    tr.is_known = is_known
            if ran_recognition:
                rec_ms = (time.perf_counter() - t_rec0) * 1000.0
                self._rec_times.append(rec_ms)
        else:
            t_trk0 = time.perf_counter()
            tracks = self.tracker.track_only(gray)
            trk_ms = (time.perf_counter() - t_trk0) * 1000.0
            self._trk_times.append(trk_ms)

        self._frame_idx += 1
        frame_ms = (time.perf_counter() - t_start) * 1000.0
        self._frame_times.append(frame_ms)

        now = time.perf_counter()
        if now - self._last_sys_poll >= 0.5:
            self._cached_cpu = float(self._process.cpu_percent(interval=None))
            self._cached_ram_mb = float(
                self._process.memory_info().rss / (1024.0 * 1024.0)
            )
            self._last_sys_poll = now

        avg_frame_ms = float(np.mean(self._frame_times)) if self._frame_times else frame_ms
        fps = 1000.0 / max(avg_frame_ms, 0.01)

        outputs = [self._track_to_output(tr) for tr in tracks if tr.missed_detections <= 1]
        annotated = frame.copy() if draw_overlay else frame
        if draw_overlay:
            self._draw_annotations(annotated, outputs, fps)

        metrics = PipelineMetrics(
            fps=fps,
            frame_time_ms=avg_frame_ms,
            detect_latency_ms=float(np.mean(self._det_times)) if self._det_times else 0.0,
            recognize_latency_ms=float(np.mean(self._rec_times)) if self._rec_times else 0.0,
            track_latency_ms=float(np.mean(self._trk_times)) if self._trk_times else 0.0,
            cpu_percent=self._cached_cpu,
            ram_mb=self._cached_ram_mb,
            active_faces=len(outputs),
            enrolled_identities=self.matcher.identity_count,
        )
        return FrameResult(
            annotated_frame=annotated,
            faces=outputs,
            metrics=metrics,
            ran_detection=ran_detection,
            ran_recognition=ran_recognition,
        )

    @staticmethod
    def _track_to_output(tr: FaceTrack) -> RecognizedFaceOutput:
        x, y, w, h = [int(round(v)) for v in tr.bbox]
        return RecognizedFaceOutput(
            track_id=tr.track_id,
            bbox=(x, y, w, h),
            name=tr.confirmed_name,
            similarity=tr.confirmed_similarity,
            is_known=tr.is_known,
            det_score=tr.det_score,
        )

    @staticmethod
    def _draw_annotations(
        frame: np.ndarray, faces: list[RecognizedFaceOutput], fps: float
    ) -> None:
        for f in faces:
            x, y, w, h = f.bbox
            color = (46, 204, 113) if f.is_known else (0, 140, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"{f.name} ({f.similarity:.2f})"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2
            )
            ly1 = max(0, y - th - baseline - 8)
            ly2 = max(th + baseline + 8, y)
            cv2.rectangle(frame, (x, ly1), (x + tw + 10, ly2), color, -1)
            cv2.putText(
                frame,
                label,
                (x + 5, ly2 - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (15, 15, 15),
                2,
                cv2.LINE_AA,
            )

        hud = f"FPS: {fps:.1f} | Faces: {len(faces)}"
        cv2.putText(
            frame,
            hud,
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
