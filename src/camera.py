"""Headless OpenCV camera capture helper for short video recording."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import time
from typing import Callable

import cv2

from src.config import AppConfig


@dataclass(slots=True)
class CameraRecordingResult:
    """Outcome of a headless webcam recording session."""

    success: bool
    video_path: Path | None
    frames_captured: int
    elapsed_seconds: float
    message: str


def record_camera_clip(
    config: AppConfig,
    duration_seconds: float,
    camera_index: int | None = None,
    output_path: str | Path | None = None,
    cancel_check: Callable[[], bool] | None = None,
    capture_factory: Callable[[int], cv2.VideoCapture] | None = None,
) -> CameraRecordingResult:
    """Open webcam headlessly, record for `duration_seconds`, and release camera."""
    t0 = time.perf_counter()
    cam_idx = config.camera_index if camera_index is None else int(camera_index)
    duration = max(0.5, float(duration_seconds))

    cap = capture_factory(cam_idx) if capture_factory else cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        return CameraRecordingResult(
            success=False,
            video_path=None,
            frames_captured=0,
            elapsed_seconds=time.perf_counter() - t0,
            message=f"Cannot open camera device index {cam_idx}.",
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(
            prefix="cam_record_", suffix=".mp4", delete=False
        )
        out_path = Path(tmp.name)
        tmp.close()
    else:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    writer: cv2.VideoWriter | None = None
    frames_captured = 0
    record_start: float | None = None
    warmup_deadline = t0 + max(5.0, duration + 2.0)
    target_fps = float(config.camera_record_fps)
    frame_interval = 1.0 / max(1.0, target_fps)
    next_write_t = 0.0

    try:
        while True:
            if cancel_check and cancel_check():
                if writer is not None:
                    writer.release()
                    writer = None
                out_path.unlink(missing_ok=True)
                return CameraRecordingResult(
                    success=False,
                    video_path=None,
                    frames_captured=frames_captured,
                    elapsed_seconds=time.perf_counter() - t0,
                    message="Camera recording cancelled.",
                )

            now = time.perf_counter()
            if record_start is not None and (now - record_start) >= duration:
                break
            if record_start is None and now >= warmup_deadline:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            if record_start is None:
                record_start = time.perf_counter()

            h, w = frame.shape[:2]
            if writer is None:
                reported_fps = float(
                    cap.get(cv2.CAP_PROP_FPS) or config.camera_record_fps
                )
                if 1.0 < reported_fps <= 30.0:
                    target_fps = reported_fps
                else:
                    target_fps = float(config.camera_record_fps)
                frame_interval = 1.0 / max(1.0, target_fps)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, target_fps, (w, h))
                if not writer.isOpened():
                    return CameraRecordingResult(
                        success=False,
                        video_path=None,
                        frames_captured=0,
                        elapsed_seconds=time.perf_counter() - t0,
                        message=f"Failed to initialize video writer at {out_path}.",
                    )
                next_write_t = time.perf_counter()

            now_write = time.perf_counter()
            if now_write >= next_write_t:
                writer.write(frame)
                frames_captured += 1
                next_write_t = now_write + frame_interval
            else:
                time.sleep(min(0.005, next_write_t - now_write))
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    elapsed = time.perf_counter() - t0
    if frames_captured == 0:
        out_path.unlink(missing_ok=True)
        return CameraRecordingResult(
            success=False,
            video_path=None,
            frames_captured=0,
            elapsed_seconds=elapsed,
            message=f"Camera index {cam_idx} opened, but captured 0 frames.",
        )

    return CameraRecordingResult(
        success=True,
        video_path=out_path,
        frames_captured=frames_captured,
        elapsed_seconds=elapsed,
        message=f"Recorded {frames_captured} frames in {elapsed:.2f}s.",
    )
