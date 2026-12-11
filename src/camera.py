"""Dedicated RTSP / webcam frame reader with 1-slot latest-frame buffer and auto-reconnect."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from src.config import CameraConfig
from src.logger import logger


log = logger["info"]
debug_log = logger["debug"]


@dataclass(slots=True)
class FramePacket:
    """Single captured frame stored in the latest-frame buffer."""

    frame: np.ndarray
    seq_id: int
    captured_mono: float


def _open_cv_capture(source: str | int, transport: str) -> cv2.VideoCapture:
    if isinstance(source, str) and source.lower().startswith("rtsp://"):
        # Note: FFmpeg RTSP transport is best configured on URL or OpenCV backend
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


class VideoStreamReader:
    """Reads RTSP stream (or webcam fallback) on a dedicated thread with zero backlog."""

    def __init__(
        self,
        config: CameraConfig,
        capture_factory: Callable[[str | int], Any] | None = None,
    ) -> None:
        self.config = config
        self._capture_factory = capture_factory

        self._lock = threading.Lock()
        self._latest: FramePacket | None = None
        self._seq_id = 0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._connected = False
        self._reconnect_count = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"camera-reader-{self.config.camera_id}",
            daemon=True,
        )
        self._thread.start()
        mode = "RTSP" if self.config.is_rtsp else f"Webcam({self.config.webcam_index})"
        log.info(f"[CAMERA] Reader started | camera={self.config.camera_id} mode={mode}")

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None
        self._connected = False
        with self._lock:
            self._latest = None
        log.info(f"[CAMERA] Reader stopped | camera={self.config.camera_id}")

    def get_latest_frame(self, last_seq_id: int = 0) -> FramePacket | None:
        """Return newest frame if unseen (`seq_id > last_seq_id`) and within max_frame_age."""
        with self._lock:
            pkt = self._latest
        if pkt is None or pkt.seq_id <= last_seq_id:
            return None
        age_limit = float(self.config.max_frame_age_seconds)
        if age_limit > 0 and (time.monotonic() - pkt.captured_mono) > age_limit:
            return None
        return pkt

    def _open_capture(self) -> Any:
        source = self.config.source
        if self._capture_factory is not None:
            return self._capture_factory(source)
        return _open_cv_capture(source, self.config.transport)

    def _publish(self, frame: np.ndarray) -> None:
        now_mono = time.monotonic()
        with self._lock:
            self._seq_id += 1
            self._latest = FramePacket(
                frame=frame, seq_id=self._seq_id, captured_mono=now_mono
            )

    def _run_loop(self) -> None:
        backoff = max(0.2, float(self.config.reconnect_delay))
        max_backoff = max(backoff, float(self.config.reconnect_max_delay))
        max_failures = max(1, int(self.config.max_read_failures))
        read_timeout = max(0.5, float(self.config.read_timeout_seconds))

        proc_fps = max(0.1, float(self.config.processing_fps))
        decode_interval = (
            min(0.5, 0.5 / proc_fps)
            if (self.config.use_grab_skip and self.config.is_rtsp)
            else 0.0
        )
        opened_once = False

        while not self._stop_event.is_set():
            cap = None
            try:
                cap = self._open_capture()
                if cap is None or not cap.isOpened():
                    raise ConnectionError(f"Cannot open video source: {self.config.source}")

                self._connected = True
                self._last_error = None
                if opened_once:
                    self._reconnect_count += 1
                    log.info(
                        f"[CAMERA] Reconnected | camera={self.config.camera_id} total_reconnects={self._reconnect_count}"
                    )
                else:
                    opened_once = True
                    log.info(f"[CAMERA] Connected | camera={self.config.camera_id} source={self.config.source}")

                backoff = max(0.2, float(self.config.reconnect_delay))
                failures = 0
                last_ok_mono = time.monotonic()
                last_decode_mono = 0.0
                use_grab = bool(
                    decode_interval > 0 and hasattr(cap, "grab") and hasattr(cap, "retrieve")
                )

                while not self._stop_event.is_set():
                    now_mono = time.monotonic()
                    if (now_mono - last_ok_mono) > read_timeout:
                        raise TimeoutError(f"No valid frames for {read_timeout:.1f}s")

                    if use_grab:
                        if not cap.grab():
                            failures += 1
                            if failures >= max_failures:
                                raise ConnectionError(f"grab() failed {failures} times")
                            self._stop_event.wait(0.02)
                            continue
                        if (now_mono - last_decode_mono) >= decode_interval:
                            ok, frame = cap.retrieve()
                            if not ok or frame is None or frame.size == 0:
                                failures += 1
                                if failures >= max_failures:
                                    raise ConnectionError("retrieve() failed repeatedly")
                                self._stop_event.wait(0.01)
                                continue
                            last_decode_mono = now_mono
                            last_ok_mono = now_mono
                            failures = 0
                            self._publish(frame)
                        else:
                            last_ok_mono = now_mono
                            failures = 0
                    else:
                        ok, frame = cap.read()
                        if not ok or frame is None or frame.size == 0:
                            failures += 1
                            if failures >= max_failures:
                                raise ConnectionError(f"read() failed {failures} times")
                            self._stop_event.wait(0.02)
                            continue
                        last_ok_mono = now_mono
                        failures = 0
                        self._publish(frame)

            except Exception as exc:
                self._connected = False
                self._last_error = str(exc)
                log.error(
                    f"[CAMERA] Disconnected | camera={self.config.camera_id} reason=\"{exc}\" retry_in={backoff:.1f}s"
                )
                debug_log.debug(
                    "[CAMERA] Reconnect backoff | camera=%s failures=%d next_delay=%.1fs",
                    self.config.camera_id,
                    self._reconnect_count,
                    backoff,
                )
            finally:
                self._connected = False
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

            if self._stop_event.is_set():
                break
            self._stop_event.wait(backoff)
            backoff = min(max_backoff, backoff * 2.0)
