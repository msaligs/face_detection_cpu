"""Main automated RTSP/webcam attendance runner."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from pathlib import Path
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
from src.detector import YuNetDetector
from src.logger import logger
from src.recognizer import BaseFaceRecognizer, GalleryMatcher, create_recognizer
from src.roi import ROIFilter
from src.scheduler import OperatingScheduler
from src.tracker import CentroidIoUTracker, FaceTrack, TrackRecognitionController, TrackState


app_log = logger["info"]
face_log = logger["face"]


def _log_both_banner(char: str, lines: list[str]) -> None:
    """Write a glanceable banner to both application and face recognition log files."""
    border = char * 72
    for target in (app_log, face_log):
        target.info(border)
        for line in lines:
            target.info(line)
        target.info(border)


def _fit_frame_max_dim(frame: np.ndarray, max_dim: int) -> np.ndarray:
    if max_dim <= 0:
        return frame
    h, w = frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return frame
    scale = float(max_dim) / float(largest)
    return cv2.resize(
        frame,
        (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )


def _encode_face_jpeg_base64(
    frame: np.ndarray,
    bbox: np.ndarray,
    thumbnail_path: Path | None = None,
    jpeg_quality: int = 85,
) -> str:
    """Encode a padded face crop from `frame` (or fallback thumbnail) as raw JPEG base64."""
    quality = max(10, min(100, int(jpeg_quality)))
    if frame is not None and frame.size > 0 and bbox is not None and len(bbox) >= 4:
        fh, fw = frame.shape[:2]
        x, y, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        pad_x = 0.15 * bw
        pad_y = 0.15 * bh
        x1 = max(0, int(round(x - pad_x)))
        y1 = max(0, int(round(y - pad_y)))
        x2 = min(fw, int(round(x + bw + pad_x)))
        y2 = min(fh, int(round(y + bh + pad_y)))
        if x2 > x1 and y2 > y1:
            crop = frame[y1:y2, x1:x2]
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                return base64.b64encode(buf.tobytes()).decode("ascii")

    if thumbnail_path is not None and thumbnail_path.exists():
        try:
            return base64.b64encode(thumbnail_path.read_bytes()).decode("ascii")
        except OSError:
            pass
    return ""


@dataclass
class FrameOutcome:
    """Result of processing one sampled frame."""

    attendance_date: str
    detections_total: int
    detections_in_roi: int
    active_tracks: int
    sface_calls: int
    detection_ms: float
    total_ms: float
    newly_registered: list[UserRecord] = field(default_factory=list)
    newly_marked: list[AttendanceMarkResult] = field(default_factory=list)


class AttendanceSystem:
    """Orchestrates camera reading, YuNet detection, ROI, tracking, SFace, and attendance."""

    def __init__(
        self,
        config: AppConfig,
        database: FaceDatabase | None = None,
        detector: YuNetDetector | None = None,
        recognizer: BaseFaceRecognizer | None = None,
        scheduler: OperatingScheduler | None = None,
        capture_factory: Callable[[str | int], Any] | None = None,
        api_sender: SenderFn | None = None,
    ) -> None:
        self.config = config
        self.config.apply_opencv_threading()

        self.database = database or FaceDatabase(config)
        self.scheduler = scheduler or OperatingScheduler(config.schedule)

        self.detector = detector or YuNetDetector(
            model_path=config.paths.yunet_model,
            input_size=(640, 480),
            conf_threshold=config.detection.conf_threshold,
            nms_threshold=config.detection.nms_threshold,
            top_k=config.detection.top_k,
            input_scale=config.detection.input_scale,
        )
        self.recognizer = recognizer or create_recognizer(
            architecture=config.recognition.architecture,
            model_path=config.recognition.model_path or config.paths.sface_model,
            embedding_dim=config.recognition.embedding_dim,
        )

        self.roi_filter = ROIFilter(config.roi)
        self.tracker = CentroidIoUTracker(config.tracking)
        self.matcher = GalleryMatcher(embedding_dim=self.recognizer.embedding_dim)
        self._user_map: dict[str, UserRecord] = {}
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
        self._marked_today: set[int] = self.database.get_marked_user_ids_for_date(
            self._current_date
        )
        self._frame_counter = 0
        self._stop_event = threading.Event()
        self._stop_reason = "completed"

        # Log-deduplication state so consecutive identical frames don't spam face_recognition.log
        self._last_detect_sig: tuple[int, int, int] | None = None
        self._known_tracks: dict[int, tuple[str | None, float]] = {}
        self._last_quality_reason: dict[int, str] = {}
        self._logged_already_marked_tracks: set[int] = set()
        self._logged_cooldown_tracks: set[int] = set()

        # Per-operating-window counters for readable end-of-hours summary
        self._window_started_dt = self.scheduler.now()
        self._window_date = self._current_date
        self._window_frames = 0
        self._window_detected = 0
        self._window_in_roi = 0
        self._window_sface_calls = 0
        self._window_quality_skips = 0
        self._window_dup_skips = 0

    def reload_gallery(self) -> int:
        gallery, user_map = self.database.load_gallery_with_users()
        self.matcher.update_gallery(gallery)
        self._user_map = user_map
        app_log.info(
            f"[APP] Gallery loaded | users={self.matcher.identity_count} embeddings={self.matcher.embedding_count}"
        )
        return self.matcher.identity_count

    def _sync_calendar_day(self, today: str) -> None:
        if today != self._current_date:
            old_date = self._current_date
            self._current_date = today
            self._marked_today = self.database.get_marked_user_ids_for_date(today)
            self._logged_already_marked_tracks.clear()
            for tr in self.tracker.tracks:
                tr.attendance_marked = False
            app_log.info(f"[APP] Calendar day rollover | from={old_date} to={today}")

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
        """Write a clean, readable summary of attendance, new faces, and API status to event_pp.log."""
        summary_date = self._window_date or self.scheduler.today_str(end_dt)
        attendance_rows = list(reversed(self.database.list_attendance(date=summary_date, limit=500)))
        new_users = self.database.list_users_created_on(summary_date)
        total_users = self.database.count_users()
        outbox = self.database.get_outbox_summary()

        start_str = self._window_started_dt.strftime("%H:%M:%S")
        end_str = end_dt.strftime("%H:%M:%S %Z")
        api_mode = "enabled" if self.config.api.enabled else "disabled"

        lines = [
            f"-------------------- {heading} ({summary_date}) --------------------",
            f"  Camera           : {self.config.camera.camera_id} | Active Window: {start_str} -> {end_str}",
            f"  Attendance Marked: {len(attendance_rows)} person(s)",
        ]
        for idx, rec in enumerate(attendance_rows, start=1):
            t_part = rec.marked_at.split("T", 1)[1][:8] if "T" in rec.marked_at else rec.marked_at
            lines.append(
                f"    {idx}. {rec.full_name} (user_id={rec.user_id}) | time={t_part} | sim={rec.similarity:.2f}"
            )

        lines.append(
            f"  New Faces Stored : {len(new_users)} new today | Total gallery users: {total_users}"
        )
        for u in new_users:
            lines.append(
                f"    - {u.fullName} (user_id={u.id}, samples={u.sample_count}, quality={u.avg_quality:.2f})"
            )

        lines.append(
            f"  Pipeline Stats   : frames={self._window_frames} | faces_detected={self._window_detected} | "
            f"in_roi={self._window_in_roi} | sface_calls={self._window_sface_calls} | "
            f"quality_skips={self._window_quality_skips} | dup_skips={self._window_dup_skips}"
        )
        lines.append(
            f"  API Outbox       : api={api_mode} | pending={outbox['pending']} delivered={outbox['delivered']} "
            f"in_flight={outbox['in_flight']} dead_letter={outbox['dead_letter']}"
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

    def _register_and_confirm_track(self, tr: FaceTrack, frame_num: int) -> UserRecord | None:
        """Store embeddings for a new unknown person and confirm their track."""
        if not tr.unknown_samples:
            return None
        embs = np.vstack([s[0] for s in tr.unknown_samples]).astype(np.float32)
        avg_q = float(np.mean([s[1] for s in tr.unknown_samples]))
        best_thumb = max(tr.unknown_samples, key=lambda s: s[1])[2]
        source = "rtsp" if self.config.camera.is_rtsp else "webcam"

        user = self.database.register_new_person(
            embeddings=embs,
            avg_quality=avg_q,
            source_type=source,
            thumbnail=best_thumb,
            created_at=self.scheduler.now().replace(microsecond=0).isoformat(),
        )
        self.reload_gallery()

        tr.state = TrackState.CONFIRMED
        tr.confirmed_gallery_key = user.fullName
        tr.confirmed_similarity = 1.0
        tr.unknown_attempts = 0
        tr.uncertain_attempts = 0
        tr.unknown_samples.clear()
        tr.candidate_history.clear()

        face_log.info(
            f"[REGISTER] frame=#{frame_num} track={tr.track_id} NEW_USER_STORED "
            f"user_id={user.id} name={user.fullName} samples={user.sample_count} avg_quality={avg_q:.2f}"
        )
        return user

    def process_frame(
        self, frame: np.ndarray, now_mono: float | None = None
    ) -> FrameOutcome:
        """Detect, filter ROI, track, recognize/auto-register, and mark daily attendance."""
        t0 = time.perf_counter()
        self._frame_counter += 1
        frame_num = self._frame_counter

        mono_ts = time.monotonic() if now_mono is None else float(now_mono)
        now_dt = self.scheduler.now()
        today = self.scheduler.today_str(now_dt)
        self._sync_calendar_day(today)

        proc_frame = _fit_frame_max_dim(frame, self.config.camera.max_inference_dim)
        fh, fw = proc_frame.shape[:2]

        t_det0 = time.perf_counter()
        all_dets = self.detector.detect(proc_frame)
        roi_dets = self.roi_filter.filter_detections(all_dets, fw, fh)
        det_ms = (time.perf_counter() - t_det0) * 1000.0

        tracks = self.tracker.update(roi_dets, mono_ts)
        self._window_frames += 1
        self._window_detected += len(all_dets)
        self._window_in_roi += len(roi_dets)

        # Log [DETECT] only when counts change (avoids identical consecutive frame dumps)
        detect_sig = (len(all_dets), len(roi_dets), len(tracks))
        if detect_sig != self._last_detect_sig:
            self._last_detect_sig = detect_sig
            face_log.info(
                f"[DETECT] frame=#{frame_num} detected={len(all_dets)} in_roi={len(roi_dets)} "
                f"active_tracks={len(tracks)} det_ms={det_ms:.1f}"
            )

        # Log tracks that entered or exited view
        current_ids = {tr.track_id for tr in tracks}
        for expired_id in sorted(set(self._known_tracks) - current_ids):
            name, started_ts = self._known_tracks.pop(expired_id)
            self._last_quality_reason.pop(expired_id, None)
            self._logged_already_marked_tracks.discard(expired_id)
            self._logged_cooldown_tracks.discard(expired_id)
            dur = max(0.0, mono_ts - started_ts)
            face_log.info(
                f"[TRACK] frame=#{frame_num} track={expired_id} LEFT name={name or 'UNKNOWN'} duration={dur:.1f}s"
            )

        sface_calls = 0
        newly_registered: list[UserRecord] = []
        newly_marked: list[AttendanceMarkResult] = []
        source_type = "rtsp" if self.config.camera.is_rtsp else "webcam"

        for tr in tracks:
            if tr.track_id not in self._known_tracks:
                self._known_tracks[tr.track_id] = (None, mono_ts)
                face_log.info(
                    f"[TRACK] frame=#{frame_num} track={tr.track_id} ENTERED det_score={tr.det_score:.2f}"
                )

            if not tr.matched_current_frame:
                continue

            step = self.controller.evaluate_track(tr, proc_frame, mono_ts)

            # Log quality failure only when the rejection reason changes for this track
            if step.quality is not None and not step.quality.acceptable:
                self._window_quality_skips += 1
                prev_reason = self._last_quality_reason.get(tr.track_id)
                if prev_reason != step.quality.reason:
                    self._last_quality_reason[tr.track_id] = step.quality.reason
                    face_log.info(
                        f"[QUALITY] frame=#{frame_num} track={tr.track_id} SKIPPED reason=\"{step.quality.reason}\" "
                        f"size={step.quality.face_size:.0f}px det={tr.det_score:.2f} "
                        f"sharp={step.quality.sharpness:.1f} bright={step.quality.brightness:.1f}"
                    )
            else:
                self._last_quality_reason.pop(tr.track_id, None)

            if tr.state == TrackState.UNKNOWN_COOLDOWN and not step.ran_recognition:
                if tr.track_id not in self._logged_cooldown_tracks:
                    self._logged_cooldown_tracks.add(tr.track_id)
                    face_log.info(
                        f"[RECOGNIZE] frame=#{frame_num} track={tr.track_id} COOLDOWN (waiting retry/quality_gain)"
                    )

            if step.ran_recognition:
                sface_calls += 1
                self._window_sface_calls += 1
                self._logged_cooldown_tracks.discard(tr.track_id)
                if step.match is not None:
                    q_val = step.quality.quality_score if step.quality else 0.0
                    face_log.info(
                        f"[RECOGNIZE] frame=#{frame_num} track={tr.track_id} known={step.match.is_known} "
                        f"name={step.match.name} best_candidate={step.match.best_candidate} "
                        f"score={step.match.best_score:.3f} state={step.state.value} quality={q_val:.2f}"
                    )

            if step.ready_to_register_new:
                new_user = self._register_and_confirm_track(tr, frame_num)
                if new_user is not None:
                    newly_registered.append(new_user)

            if tr.state == TrackState.CONFIRMED and tr.confirmed_gallery_key:
                _, started_ts = self._known_tracks.get(tr.track_id, (None, mono_ts))
                self._known_tracks[tr.track_id] = (tr.confirmed_gallery_key, started_ts)

            if (
                tr.state == TrackState.CONFIRMED
                and tr.confirmed_gallery_key
                and not tr.attendance_marked
            ):
                user = self._user_map.get(tr.confirmed_gallery_key) or self.database.get_user(
                    tr.confirmed_gallery_key
                )
                if user is None:
                    continue

                if user.id in self._marked_today:
                    tr.attendance_marked = True
                    self._window_dup_skips += 1
                    if tr.track_id not in self._logged_already_marked_tracks:
                        self._logged_already_marked_tracks.add(tr.track_id)
                        face_log.info(
                            f"[ATTENDANCE] ALREADY_MARKED frame=#{frame_num} user_id={user.id} "
                            f"name={user.fullName} date={today} track={tr.track_id} (skipped duplicate)"
                        )
                    continue

                image_b64 = ""
                if self.config.api.payload.include_image:
                    image_b64 = _encode_face_jpeg_base64(
                        proc_frame,
                        tr.bbox,
                        thumbnail_path=user.thumbnail_path,
                        jpeg_quality=self.config.api.payload.image_jpeg_quality,
                    )

                res = self.database.mark_daily_attendance(
                    user_id=user.id,
                    full_name=user.fullName,
                    attendance_date=today,
                    marked_at=now_dt.replace(microsecond=0).isoformat(),
                    auth_time=now_dt.strftime("%H:%M:%S"),
                    camera_id=self.config.camera.camera_id,
                    similarity=tr.confirmed_similarity,
                    source_type=source_type,
                    track_id=tr.track_id,
                    endpoint_url=self.config.api.endpoint_url,
                    max_attempts=self.config.api.max_attempts,
                    user_email=user.email,
                    user_phone=user.phone,
                    image_base64=image_b64,
                )
                tr.attendance_marked = True
                self._marked_today.add(user.id)
                if res.created:
                    newly_marked.append(res)
                    api_state = "queued_for_api" if self.config.api.enabled else "saved_local_api_off"
                    face_log.info(
                        f"[ATTENDANCE] MARKED frame=#{frame_num} user_id={user.id} name={user.fullName} "
                        f"date={today} time={now_dt.strftime('%H:%M:%S')} camera={self.config.camera.camera_id} "
                        f"track={tr.track_id} sim={tr.confirmed_similarity:.3f} outbox_id={res.outbox_id} ({api_state})"
                    )
                    if self.config.api.enabled:
                        self.outbox.notify()
                elif tr.track_id not in self._logged_already_marked_tracks:
                    self._logged_already_marked_tracks.add(tr.track_id)
                    self._window_dup_skips += 1
                    face_log.info(
                        f"[ATTENDANCE] ALREADY_MARKED frame=#{frame_num} user_id={user.id} "
                        f"name={user.fullName} date={today} track={tr.track_id} (db_dedup)"
                    )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return FrameOutcome(
            attendance_date=today,
            detections_total=len(all_dets),
            detections_in_roi=len(roi_dets),
            active_tracks=len(tracks),
            sface_calls=sface_calls,
            detection_ms=det_ms,
            total_ms=total_ms,
            newly_registered=newly_registered,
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
                        app_log.exception(f"[APP] Frame processing error: {exc}")
                        face_log.exception(f"[ERROR] frame=#{self._frame_counter} error={exc}")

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
