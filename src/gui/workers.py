"""Background QThread workers for live recognition and webcam/video enrollment."""

from __future__ import annotations

import threading

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from src.config import AppConfig
from src.database import FaceDatabase
from src.detector import YuNetDetector
from src.enrollment import EnrollmentResult, EnrollmentStepStatus, FaceEnroller
from src.pipeline import FaceRecognitionPipeline, FrameResult
from src.recognizer import SFaceRecognizer


class LiveRecognitionWorker(QThread):
    """Captures webcam frames and runs the CPU recognition pipeline off the UI thread."""

    frame_ready = pyqtSignal(object)  # FrameResult
    error_occurred = pyqtSignal(str)
    stopped_cleanly = pyqtSignal()

    def __init__(self, pipeline: FaceRecognitionPipeline, camera_index: int = 0) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.camera_index = int(camera_index)
        self._stop_event = threading.Event()
        self._reload_requested = threading.Event()
        self._lock = threading.Lock()

    def stop(self) -> None:
        self._stop_event.set()

    def request_gallery_reload(self) -> None:
        self._reload_requested.set()

    def update_runtime_params(
        self,
        similarity_threshold: float | None = None,
        detect_interval: int | None = None,
        re_embed_interval: int | None = None,
        stabilizer_window: int | None = None,
    ) -> None:
        with self._lock:
            if similarity_threshold is not None:
                self.pipeline.config.similarity_threshold = float(similarity_threshold)
            if detect_interval is not None:
                self.pipeline.config.detect_interval = max(1, int(detect_interval))
            if re_embed_interval is not None:
                self.pipeline.config.re_embed_interval = max(1, int(re_embed_interval))
            if stabilizer_window is not None:
                self.pipeline.config.stabilizer_window = max(1, int(stabilizer_window))
                self.pipeline.tracker.update_stabilizer_params(
                    window_size=self.pipeline.config.stabilizer_window,
                    confirm_frames=self.pipeline.config.confirm_frames,
                    hysteresis_margin=self.pipeline.config.hysteresis_margin,
                )

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error_occurred.emit(
                f"Failed to open webcam device index {self.camera_index}."
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.pipeline.config.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.pipeline.config.frame_height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.pipeline.reset_tracking()
        self.pipeline.reload_gallery()

        try:
            while not self._stop_event.is_set():
                if self._reload_requested.is_set():
                    self._reload_requested.clear()
                    with self._lock:
                        self.pipeline.reload_gallery()

                ok, frame = cap.read()
                if not ok or frame is None:
                    self.msleep(10)
                    continue

                with self._lock:
                    result: FrameResult = self.pipeline.process_frame(
                        frame, draw_overlay=True
                    )
                self.frame_ready.emit(result)
        finally:
            cap.release()
            self.stopped_cleanly.emit()


class EnrollmentWorker(QThread):
    """Runs webcam or video enrollment off the UI thread with live progress previews."""

    progress_ready = pyqtSignal(object)  # EnrollmentStepStatus with annotated frame
    finished_result = pyqtSignal(object)  # EnrollmentResult

    def __init__(
        self,
        config: AppConfig,
        database: FaceDatabase,
        person_name: str,
        source_kind: str,  # "webcam" or "video"
        mode: str = "replace",
        duration_seconds: float = 8.0,
        camera_index: int = 0,
        video_path: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.database = database
        self.person_name = person_name
        self.source_kind = source_kind
        self.mode = mode
        self.duration_seconds = float(duration_seconds)
        self.camera_index = int(camera_index)
        self.video_path = video_path
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        detector = YuNetDetector(
            model_path=self.config.yunet_model_path,
            input_size=(self.config.frame_width, self.config.frame_height),
            conf_threshold=self.config.det_conf_threshold,
            nms_threshold=self.config.det_nms_threshold,
            top_k=self.config.det_top_k,
            input_scale=self.config.det_input_scale,
        )
        recognizer = SFaceRecognizer(model_path=self.config.sface_model_path)
        enroller = FaceEnroller(self.config, detector, recognizer, self.database)

        def on_step(step: EnrollmentStepStatus) -> None:
            if step.frame is not None:
                vis = step.frame.copy()
                if step.face is not None:
                    x, y, w, h = [int(round(v)) for v in step.face.bbox]
                    ok = step.quality is not None and step.quality.acceptable
                    color = (46, 204, 113) if ok else (0, 165, 255)
                    cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    vis,
                    f"Samples: {step.accepted_count} | {step.status_message[:48]}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (240, 240, 240),
                    2,
                    cv2.LINE_AA,
                )
                step.frame = vis
            self.progress_ready.emit(step)

        if self.source_kind == "webcam":
            res = enroller.enroll_from_webcam(
                person_name=self.person_name,
                duration_seconds=self.duration_seconds,
                camera_index=self.camera_index,
                mode=self.mode,
                progress_cb=on_step,
                cancel_check=self._cancel_event.is_set,
            )
        else:
            res = enroller.enroll_from_video(
                person_name=self.person_name,
                video_path=self.video_path,
                mode=self.mode,
                progress_cb=on_step,
                cancel_check=self._cancel_event.is_set,
            )

        self.finished_result.emit(res)
