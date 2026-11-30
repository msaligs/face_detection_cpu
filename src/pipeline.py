"""Headless face recognition pipeline combining detection, tracking, and stabilization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.recognizer import GalleryMatcher, SFaceRecognizer
from src.tracker import FaceTrack, MultiFaceTracker


@dataclass(slots=True)
class RecognizedFaceOutput:
    """Face recognition output for one tracked face on a frame."""

    track_id: int
    bbox: tuple[int, int, int, int]
    name: str
    similarity: float
    is_known: bool
    det_score: float


@dataclass(slots=True)
class FrameResult:
    """Output of processing a single video or camera frame."""

    faces: list[RecognizedFaceOutput]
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

    def reload_gallery(self) -> int:
        """Reload enrolled identities from disk/SQLite into vectorized matcher."""
        gallery = self.database.load_gallery()
        self.matcher.update_gallery(gallery)
        return self.matcher.identity_count

    def reset_tracking(self) -> None:
        self.tracker.reset()
        self._frame_idx = 0

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """Process one BGR frame and return recognized faces."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ran_detection = (self._frame_idx % max(1, self.config.detect_interval)) == 0
        ran_recognition = False

        if ran_detection:
            detections = self.detector.detect(frame)
            tracks = self.tracker.update_with_detections(gray, detections)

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
        else:
            tracks = self.tracker.track_only(gray)

        self._frame_idx += 1
        outputs = [self._track_to_output(tr) for tr in tracks if tr.missed_detections <= 1]

        return FrameResult(
            faces=outputs,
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
