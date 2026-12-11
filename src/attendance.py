"""Main automated RTSP/webcam attendance runner."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import signal
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from src.api_outbox import APIOutboxWorker, SenderFn
from src.camera import VideoStreamReader
from src.config import AppConfig
from src.database import AttendanceMarkResult, FaceDatabase, UserRecord
from src.detector import YuNetDetector, resize_for_inference
from src.logger import logger
from src.recognizer import BaseFaceRecognizer, GalleryMatcher
from src.roi import ROIFilter
from src.scheduler import OperatingScheduler
from src.tracker import CentroidIoUTracker, TrackRecognitionController, TrackState


app_log = logger["info"]
face_log = logger["face"]
debug_log = logger["debug"]


def _log_both_banner(char: str, lines: list[str]) -> None:
    """Write a glanceable banner to both application and face recognition log files."""
    border = char * 72
    for target in (app_log, face_log):
        target.info(border)
        for line in lines:
            target.info(line)
        target.info(border)


def _encode_face_jpeg_base64(
    frame: np.ndarray,
    bbox: np.ndarray,
    jpeg_quality: int = 85,
) -> str:
    """Encode a padded face crop from the processed frame as raw JPEG base64."""
    if frame is None or frame.size == 0 or bbox is None or len(bbox) < 4:
        return ""
    quality = max(10, min(100, int(jpeg_quality)))
    fh, fw = frame.shape[:2]
    x, y, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    pad_x = 0.15 * bw
    pad_y = 0.15 * bh
    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(fw, int(round(x + bw + pad_x)))
    y2 = min(fh, int(round(y + bh + pad_y)))
    if x2 <= x1 or y2 <= y1:
        debug_log.debug("[ATTENDANCE] Empty face crop bounds (%d,%d,%d,%d)", x1, y1, x2, y2)
        return ""
    ok, buf = cv2.imencode(".jpg", frame[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


@dataclass
class FrameOutcome:
    """Result of processing one sampled frame."""

    auth_date: str
    detections_total: int
    detections_in_roi: int
    active_tracks: int
    sface_calls: int
    detection_ms: float
    total_ms: float
    newly_marked: list[AttendanceMarkResult] = field(default_factory=list)


class AttendanceSystem:
    """Orchestrates camera reading, YuNet detection, ROI, tracking, recognition, and attendance."""

    def __init__(
        self,
        config: AppConfig,
        database: FaceDatabase,
        detector: YuNetDetector,
        recognizer: BaseFaceRecognizer,
        scheduler: OperatingScheduler | None = None,
        capture_factory: Callable[[str | int], Any] | None = None,
        api_sender: SenderFn | None = None,
    ) -> None:
        self.config = config
        self.config.apply_opencv_threading()

        self.database = database
        self.detector = detector
        self.recognizer = recognizer
        self.scheduler = scheduler or OperatingScheduler(config.schedule)

        self.roi_filter = ROIFilter(config.roi)
        self.tracker = CentroidIoUTracker(config.tracking)
        self.matcher = GalleryMatcher(embedding_dim=self.recognizer.embedding_dim)
        self._user_map: dict[str, UserRecord] = {}
        self._gallery_lock = threading.RLock()
        self.reload_gallery()

        self.controller = TrackRecognitionController(
            recognizer=self.recognizer,
            matcher=self.matcher,
            rec_config=config.recognition,
            quality_config=config.quality,
        )
        self.reader = VideoStreamReader(config.camera, capture_factory=capture_factory)
        self.outbox = APIOutboxWorker(self.database, config.api, sender=api_sender)

        self._current_date = self.scheduler.today_str()
        self._marked_today: set[str] = self.database.get_marked_user_ids_for_date(
            self._current_date
        )
        self._frame_counter = 0
        self._stop_event = threading.Event()
        self._running = False
        self._stop_reason = "completed"

        # Log-deduplication state so consecutive identical frames do not spam face_recognition.log
        self._last_detect_sig: tuple[int, int, int] | None = None
        self._known_tracks: dict[int, tuple[str | None, float]] = {}
        self._last_quality_reason: dict[int, str] = {}
        self._logged_already_marked_tracks: set[int] = set()
        self._logged_cooldown_tracks: set[int] = set()

        self._window_started_dt = self.scheduler.now()
        self._window_date = self._current_date
        self._window_frames = 0
        self._window_detected = 0
        self._window_in_roi = 0
        self._window_sface_calls = 0
        self._window_quality_skips = 0
        self._window_dup_skips = 0

    @property
    def is_running(self) -> bool:
        return self._running

    def reload_gallery(self) -> int:
        gallery, user_map = self.database.load_gallery_with_users()
        with self._gallery_lock:
            self.matcher.update_gallery(gallery)
            self._user_map = user_map
            count = self.matcher.identity_count
            emb_count = self.matcher.embedding_count
        app_log.info("[APP] Gallery loaded | users=%d embeddings=%d", count, emb_count)
        return count

    def _sync_calendar_day(self, today: str) -> None:
        if today != self._current_date:
            old_date = self._current_date
            self._current_date = today
            self._marked_today = self.database.get_marked_user_ids_for_date(today)
            self._logged_already_marked_tracks.clear()
            for tr in self.tracker.tracks:
                tr.attendance_marked = False
            app_log.info("[APP] Calendar day rollover | from=%s to=%s", old_date, today)

    def _reset_window_stats(self, now_dt) -> None:
        self._window_started_dt = now_dt
        self._window_date = self.scheduler.today_str(now_dt)
        self._window_frames = 0
        self._window_detected = 0
        self._window_in_roi = 0
        self._window_sface_calls = 0
        self._window_quality_skips = 0
        self._window_dup_skips = 0

    def _log_business_summary(self, end_dt, heading: str) -> None:
        """Write an operating-window attendance and API delivery summary to event_pp.log."""
        summary_date = self._window_date or self.scheduler.today_str(end_dt)
        auth_rows = list(
            reversed(
                self.database.list_auth_logs(
                    date=summary_date, status="authenticated", limit=500
                )
            )
        )
        total_users = self.database.count_users()
        api_stats = self.database.get_api_delivery_summary()

        start_str = self._window_started_dt.strftime("%H:%M:%S")
        end_str = end_dt.strftime("%H:%M:%S %Z")
        api_mode = "enabled" if self.config.api.enabled else "disabled"

        lines = [
            f"-------------------- {heading} ({summary_date}) --------------------",
            f"  Camera           : {self.config.camera.camera_id} | Active Window: {start_str} -> {end_str}",
            f"  Attendance Marked: {len(auth_rows)} person(s) | Enrolled users: {total_users}",
        ]
        for idx, rec in enumerate(auth_rows, start=1):
            t_part = rec.timestamp.split("T", 1)[1][:8] if "T" in rec.timestamp else rec.timestamp
            lines.append(
                f"    {idx}. {rec.full_name} (user_id={rec.user_id}) | time={t_part} | sim={rec.similarity:.2f}"
            )

        lines.append(
            f"  Pipeline Stats   : frames={self._window_frames} | faces_detected={self._window_detected} | "
            f"in_roi={self._window_in_roi} | sface_calls={self._window_sface_calls} | "
            f"quality_skips={self._window_quality_skips} | dup_skips={self._window_dup_skips}"
        )
        lines.append(
            f"  API Delivery     : api={api_mode} | pending={api_stats['pending']} delivered={api_stats['delivered']} "
            f"in_flight={api_stats['in_flight']} dead_letter={api_stats['dead_letter']}"
        )
        lines.append("-" * 72)

        for line in lines:
            app_log.info(line)

    def _reset_tracking_and_log_state(self) -> None:
        self.tracker.reset()
        self._last_detect_sig = None
        self._known_tracks.clear()
        self._last_quality_reason.clear()
        self._logged_already_marked_tracks.clear()
        self._logged_cooldown_tracks.clear()

    def process_frame(
        self, frame: np.ndarray, now_mono: float | None = None
    ) -> FrameOutcome:
        """Detect, filter ROI, track, recognize, and mark daily attendance."""
        t0 = time.perf_counter()
        self._frame_counter += 1
        frame_num = self._frame_counter

        mono_ts = time.monotonic() if now_mono is None else float(now_mono)
        now_dt = self.scheduler.now()
        today = self.scheduler.today_str(now_dt)
        self._sync_calendar_day(today)

        proc_frame = resize_for_inference(frame, self.config.camera.max_inference_dim)
        fh, fw = proc_frame.shape[:2]

        t_det0 = time.perf_counter()
        all_dets = self.detector.detect(proc_frame)
        roi_dets = self.roi_filter.filter_detections(all_dets, fw, fh)
        det_ms = (time.perf_counter() - t_det0) * 1000.0

        tracks = self.tracker.update(roi_dets, mono_ts)
        self._window_frames += 1
        self._window_detected += len(all_dets)
        self._window_in_roi += len(roi_dets)

        detect_sig = (len(all_dets), len(roi_dets), len(tracks))
        if detect_sig != self._last_detect_sig:
            self._last_detect_sig = detect_sig
            face_log.info(
                "[DETECT] frame=#%d detected=%d in_roi=%d active_tracks=%d det_ms=%.1f",
                frame_num,
                len(all_dets),
                len(roi_dets),
                len(tracks),
                det_ms,
            )

        current_ids = {tr.track_id for tr in tracks}
        for expired_id in sorted(set(self._known_tracks) - current_ids):
            name, started_ts = self._known_tracks.pop(expired_id)
            self._last_quality_reason.pop(expired_id, None)
            self._logged_already_marked_tracks.discard(expired_id)
            self._logged_cooldown_tracks.discard(expired_id)
            dur = max(0.0, mono_ts - started_ts)
            face_log.info(
                "[TRACK] frame=#%d track=%d LEFT name=%s duration=%.1fs",
                frame_num,
                expired_id,
                name or "UNKNOWN",
                dur,
            )

        sface_calls = 0
        newly_marked: list[AttendanceMarkResult] = []

        for tr in tracks:
            if tr.track_id not in self._known_tracks:
                self._known_tracks[tr.track_id] = (None, mono_ts)
                face_log.info(
                    "[TRACK] frame=#%d track=%d ENTERED det_score=%.2f",
                    frame_num,
                    tr.track_id,
                    tr.det_score,
                )

            if not tr.matched_current_frame:
                continue

            with self._gallery_lock:
                step = self.controller.evaluate_track(tr, proc_frame, mono_ts)

            if step.quality is not None and not step.quality.acceptable:
                self._window_quality_skips += 1
                prev_reason = self._last_quality_reason.get(tr.track_id)
                if prev_reason != step.quality.reason:
                    self._last_quality_reason[tr.track_id] = step.quality.reason
                    face_log.info(
                        '[QUALITY] frame=#%d track=%d SKIPPED reason="%s" size=%.0fpx det=%.2f sharp=%.1f bright=%.1f',
                        frame_num,
                        tr.track_id,
                        step.quality.reason,
                        step.quality.face_size,
                        tr.det_score,
                        step.quality.sharpness,
                        step.quality.brightness,
                    )
            else:
                self._last_quality_reason.pop(tr.track_id, None)

            if tr.state == TrackState.UNKNOWN_COOLDOWN and not step.ran_recognition:
                if tr.track_id not in self._logged_cooldown_tracks:
                    self._logged_cooldown_tracks.add(tr.track_id)
                    face_log.info(
                        "[RECOGNIZE] frame=#%d track=%d COOLDOWN (waiting retry/quality_gain)",
                        frame_num,
                        tr.track_id,
                    )

            if step.ran_recognition:
                sface_calls += 1
                self._window_sface_calls += 1
                self._logged_cooldown_tracks.discard(tr.track_id)
                if step.match is not None:
                    q_val = step.quality.quality_score if step.quality else 0.0
                    cand_user = self._user_map.get(step.match.best_candidate)
                    cand_label = cand_user.full_name if cand_user else step.match.best_candidate
                    face_log.info(
                        "[RECOGNIZE] frame=#%d track=%d known=%s user_id=%s candidate=%s score=%.3f state=%s quality=%.2f",
                        frame_num,
                        tr.track_id,
                        step.match.is_known,
                        step.match.name,
                        cand_label,
                        step.match.best_score,
                        step.state.value,
                        q_val,
                    )

            if tr.state == TrackState.CONFIRMED and tr.confirmed_gallery_key:
                with self._gallery_lock:
                    user = self._user_map.get(tr.confirmed_gallery_key)
                if user is None:
                    debug_log.debug(
                        "[ATTENDANCE] Gallery key '%s' missing from user_map on frame=#%d",
                        tr.confirmed_gallery_key,
                        frame_num,
                    )
                    continue

                _, started_ts = self._known_tracks.get(tr.track_id, (None, mono_ts))
                self._known_tracks[tr.track_id] = (user.full_name, started_ts)

                if tr.attendance_marked:
                    continue

                if user.user_id in self._marked_today:
                    tr.attendance_marked = True
                    self._window_dup_skips += 1
                    if tr.track_id not in self._logged_already_marked_tracks:
                        self._logged_already_marked_tracks.add(tr.track_id)
                        face_log.info(
                            "[ATTENDANCE] ALREADY_MARKED frame=#%d user_id=%s name=%s date=%s track=%d (skipped duplicate)",
                            frame_num,
                            user.user_id,
                            user.full_name,
                            today,
                            tr.track_id,
                        )
                    continue

                image_b64 = ""
                if self.config.api.payload.include_image:
                    image_b64 = _encode_face_jpeg_base64(
                        proc_frame,
                        tr.bbox,
                        jpeg_quality=self.config.api.payload.image_jpeg_quality,
                    )

                res = self.database.mark_attendance(
                    user_id=user.user_id,
                    hub_id=user.hub_id,
                    full_name=user.full_name,
                    auth_date=today,
                    timestamp=now_dt.replace(microsecond=0).isoformat(),
                    camera_id=self.config.camera.camera_id,
                    similarity=tr.confirmed_similarity,
                    user_email=user.email,
                    user_phone=user.phone,
                    image_base64=image_b64,
                )
                tr.attendance_marked = True
                self._marked_today.add(user.user_id)
                if res.created:
                    newly_marked.append(res)
                    api_state = "queued_for_api" if self.config.api.enabled else "saved_local_api_off"
                    face_log.info(
                        "[ATTENDANCE] MARKED frame=#%d auth_log_id=%d user_id=%s name=%s date=%s camera=%s track=%d sim=%.3f (%s)",
                        frame_num,
                        res.record.id,
                        user.user_id,
                        user.full_name,
                        today,
                        self.config.camera.camera_id,
                        tr.track_id,
                        tr.confirmed_similarity,
                        api_state,
                    )
                    if self.config.api.enabled:
                        self.outbox.notify()
                elif tr.track_id not in self._logged_already_marked_tracks:
                    self._logged_already_marked_tracks.add(tr.track_id)
                    self._window_dup_skips += 1
                    face_log.info(
                        "[ATTENDANCE] ALREADY_MARKED frame=#%d user_id=%s name=%s date=%s track=%d (db_dedup)",
                        frame_num,
                        user.user_id,
                        user.full_name,
                        today,
                        tr.track_id,
                    )

        total_ms = (time.perf_counter() - t0) * 1000.0
        debug_log.debug(
            "[FRAME] #%d det=%d roi=%d tracks=%d sface=%d det_ms=%.1f total_ms=%.1f",
            frame_num,
            len(all_dets),
            len(roi_dets),
            len(tracks),
            sface_calls,
            det_ms,
            total_ms,
        )
        return FrameOutcome(
            auth_date=today,
            detections_total=len(all_dets),
            detections_in_roi=len(roi_dets),
            active_tracks=len(tracks),
            sface_calls=sface_calls,
            detection_ms=det_ms,
            total_ms=total_ms,
            newly_marked=newly_marked,
        )

    def stop(self, reason: str = "stop_requested") -> None:
        self._stop_reason = reason
        self._stop_event.set()
        self.reader.stop()
        self.outbox.stop()

    def run(self, duration_seconds: float | None = None) -> None:
        """Run attendance loop until stopped or Ctrl+C / SIGTERM."""
        def _on_signal(signum: int, _frame: Any) -> None:
            self._stop_reason = f"signal_{signum}"
            self._stop_event.set()

        installed = False
        prev_int = prev_term = None
        if threading.current_thread() is threading.main_thread():
            prev_int = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _on_signal)
            if hasattr(signal, "SIGTERM"):
                prev_term = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, _on_signal)
            installed = True

        run_started_mono = time.monotonic()
        start_dt = self.scheduler.now()
        source = (
            self.config.camera.rtsp_url
            if self.config.camera.is_rtsp
            else f"webcam:{self.config.camera.webcam_index}"
        )
        _log_both_banner(
            "=",
            [
                f"[SCRIPT START] {start_dt.strftime('%Y-%m-%d %H:%M:%S %Z')} | "
                f"camera={self.config.camera.camera_id} source={source} fps={self.config.camera.processing_fps}",
            ],
        )

        deadline = (
            time.monotonic() + float(duration_seconds)
            if duration_seconds and duration_seconds > 0
            else None
        )
        proc_fps = max(0.1, float(self.config.camera.processing_fps))
        sample_interval = 1.0 / proc_fps
        last_seq_id = 0
        was_in_window: bool | None = None
        next_tick = time.monotonic()

        try:
            self._stop_event.clear()
            self._running = True
            self.outbox.start()
            while not self._stop_event.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    self._stop_reason = "duration_completed"
                    break

                now_dt = self.scheduler.now()
                in_window = self.scheduler.is_within_operating_hours(now_dt)

                if not in_window:
                    if was_in_window is None or was_in_window:
                        wait_next = self.scheduler.seconds_until_next_window(now_dt)
                        _log_both_banner(
                            "-",
                            [
                                f"[WORKING HOURS END] {now_dt.strftime('%Y-%m-%d %H:%M:%S %Z')} | "
                                f"window={self.config.schedule.start_time}-{self.config.schedule.end_time} | "
                                f"camera paused (next_window_in={wait_next:.0f}s)"
                            ],
                        )
                        if was_in_window:
                            self._log_business_summary(now_dt, "BUSINESS HOURS SUMMARY")
                        self.reader.stop()
                        self._reset_tracking_and_log_state()
                        last_seq_id = 0
                        was_in_window = False
                    sleep_s = min(
                        float(self.config.schedule.outside_hours_poll_seconds),
                        max(0.5, self.scheduler.seconds_until_next_window()),
                    )
                    if deadline is not None:
                        sleep_s = min(sleep_s, max(0.05, deadline - time.monotonic()))
                    self._stop_event.wait(sleep_s)
                    next_tick = time.monotonic()
                    continue

                if not was_in_window:
                    sched_desc = (
                        f"{self.config.schedule.start_time}-{self.config.schedule.end_time} ({self.config.schedule.timezone})"
                        if self.config.schedule.enabled
                        else "24/7 (schedule disabled)"
                    )
                    _log_both_banner(
                        "-",
                        [
                            f"[WORKING HOURS START] {now_dt.strftime('%Y-%m-%d %H:%M:%S %Z')} | mode={sched_desc}"
                        ],
                    )
                    self._reset_window_stats(now_dt)
                    self._reset_tracking_and_log_state()
                    last_seq_id = 0
                    self.reader.start()
                    was_in_window = True
                    next_tick = time.monotonic()

                pkt = self.reader.get_latest_frame(last_seq_id=last_seq_id)
                if pkt is not None:
                    last_seq_id = pkt.seq_id
                    try:
                        self.process_frame(pkt.frame, now_mono=pkt.captured_mono)
                    except Exception as exc:
                        app_log.exception("[APP] Frame processing error: %s", exc)
                        face_log.exception("[ERROR] frame=#%d error=%s", self._frame_counter, exc)

                next_tick += sample_interval
                now_after = time.monotonic()
                if next_tick < now_after:
                    next_tick = now_after + sample_interval
                wait_s = next_tick - now_after
                if deadline is not None:
                    wait_s = min(wait_s, max(0.0, deadline - now_after))
                if wait_s > 0:
                    self._stop_event.wait(wait_s)
        finally:
            self._running = False
            self.reader.stop()
            self.outbox.stop()
            stop_dt = self.scheduler.now()
            if was_in_window:
                self._log_business_summary(stop_dt, "SESSION SUMMARY")
            uptime_s = max(0.0, time.monotonic() - run_started_mono)
            _log_both_banner(
                "=",
                [
                    f"[SCRIPT STOP] {stop_dt.strftime('%Y-%m-%d %H:%M:%S %Z')} | "
                    f"reason={self._stop_reason} uptime={uptime_s:.1f}s frames_processed={self._frame_counter}"
                ],
            )
            if installed:
                signal.signal(signal.SIGINT, prev_int)
                if hasattr(signal, "SIGTERM") and prev_term is not None:
                    signal.signal(signal.SIGTERM, prev_term)
