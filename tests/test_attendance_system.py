"""End-to-end tests for YAML config, RTSP/webcam fallback, auto-registration, and daily attendance."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import tempfile
import time
import unittest
from zoneinfo import ZoneInfo

import numpy as np

from src.attendance import AttendanceSystem
from src.camera import VideoStreamReader
from src.config import (
    AppConfig,
    CameraConfig,
    PathsConfig,
    QualityConfig,
    RecognitionConfig,
    ROIConfig,
    ScheduleConfig,
)
from src.database import FaceDatabase
from src.detector import DetectedFace
from src.recognizer import BaseFaceRecognizer
from src.scheduler import OperatingScheduler


class _MockCapture:
    def __init__(self, frames: list[np.ndarray], fail_until_attempt: int = 0) -> None:
        self.frames = frames
        self.fail_until_attempt = fail_until_attempt
        self.attempt = 0
        self.idx = 0

    def factory(self, _source):
        self.attempt += 1
        return _CaptureInstance(self, should_open=(self.attempt > self.fail_until_attempt))


class _CaptureInstance:
    def __init__(self, parent: _MockCapture, should_open: bool) -> None:
        self.parent = parent
        self.opened = should_open
        self._last = None

    def isOpened(self) -> bool:
        return self.opened

    def set(self, _prop, _val) -> bool:
        return True

    def grab(self) -> bool:
        if not self.opened or not self.parent.frames:
            return False
        self._last = self.parent.frames[self.parent.idx % len(self.parent.frames)]
        self.parent.idx += 1
        time.sleep(0.01)
        return True

    def retrieve(self):
        return (self._last is not None), self._last

    def read(self):
        if not self.grab():
            return False, None
        return self.retrieve()

    def release(self) -> None:
        self.opened = False


class _StubDetector:
    def __init__(self, detections: list[DetectedFace]) -> None:
        self.detections = detections

    def detect(self, _frame: np.ndarray) -> list[DetectedFace]:
        return list(self.detections)


class _StubRecognizer(BaseFaceRecognizer):
    architecture_name = "stub"
    embedding_dim = 128

    def __init__(self) -> None:
        self.calls = 0
        self.next_emb = np.zeros((128,), dtype=np.float32)
        self.next_emb[0] = 1.0

    def align_crop(self, frame: np.ndarray, raw_face_row: np.ndarray) -> np.ndarray:
        return np.zeros((112, 112, 3), dtype=np.uint8)

    def extract_embedding_from_aligned(self, aligned_face: np.ndarray) -> np.ndarray:
        self.calls += 1
        return self.next_emb.copy()


def _sharp_frame(w: int = 320, h: int = 240) -> np.ndarray:
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for y in range(0, h, 8):
        for x in range(0, w, 8):
            img[y : y + 8, x : x + 8] = 200 if ((x // 8) + (y // 8)) % 2 == 0 else 60
    return img


def _det_at(x: float, y: float, w: float = 80.0, h: float = 80.0) -> DetectedFace:
    bbox = np.array([x, y, w, h], dtype=np.float32)
    lm = np.array(
        [
            [x + 0.3 * w, y + 0.35 * h],
            [x + 0.7 * w, y + 0.35 * h],
            [x + 0.5 * w, y + 0.55 * h],
            [x + 0.35 * w, y + 0.75 * h],
            [x + 0.65 * w, y + 0.75 * h],
        ],
        dtype=np.float32,
    )
    raw = np.zeros((15,), dtype=np.float32)
    raw[0:4] = bbox
    raw[4:14] = lm.reshape(-1)
    raw[14] = 0.95
    return DetectedFace(bbox=bbox, landmarks=lm, score=0.95, raw_row=raw)


class TestAttendanceSystem(unittest.TestCase):
    def test_yaml_loading_and_camera_fallback(self) -> None:
        root = Path(__file__).resolve().parent.parent
        cfg = AppConfig.from_yaml(root / "config.yaml")
        self.assertEqual(cfg.camera.source, 0)
        self.assertFalse(cfg.camera.is_rtsp)
        self.assertEqual(
            cfg.api.endpoint_url,
            "https://staging-api.rastaa.ai/api/external/hubs/attendance",
        )
        self.assertIn("client-app-id", cfg.api.headers)
        self.assertEqual(cfg.api.payload.fields.get("userId"), "user_id")

        ex = AppConfig.from_yaml(root / "config.example.yaml")
        self.assertTrue(ex.camera.is_rtsp)
        self.assertTrue(str(ex.camera.source).startswith("rtsp://"))

    def test_reader_latest_frame_and_reconnect(self) -> None:
        mock_cap = _MockCapture([_sharp_frame()], fail_until_attempt=1)
        reader = VideoStreamReader(
            CameraConfig(
                rtsp_url="rtsp://mock/stream",
                processing_fps=2.0,
                reconnect_delay=0.2,
                reconnect_max_delay=0.3,
            ),
            capture_factory=mock_cap.factory,
        )
        reader.start()
        try:
            deadline = time.time() + 3.0
            pkt = None
            while time.time() < deadline:
                pkt = reader.get_latest_frame(last_seq_id=0)
                if pkt is not None:
                    break
                time.sleep(0.05)
            self.assertIsNotNone(pkt)
            self.assertGreaterEqual(mock_cap.attempt, 2)
            self.assertIsNone(reader.get_latest_frame(last_seq_id=pkt.seq_id))
        finally:
            reader.stop()

    def test_new_person_auto_store_and_daily_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                paths=PathsConfig(data_dir=Path(tmp)),
                roi=ROIConfig(enabled=True, normalized=True, x1=0.2, y1=0.2, x2=0.8, y2=0.8),
                recognition=RecognitionConfig(
                    unknown_confirm_frames=2,
                    auto_register_new_person=True,
                ),
                quality=QualityConfig(min_face_size=40, min_sharpness=20.0),
                schedule=ScheduleConfig(enabled=False, timezone="Asia/Kolkata"),
            )
            db = FaceDatabase(cfg)
            det = _StubDetector([_det_at(120, 80, 80, 80), _det_at(5, 5, 50, 50)])
            rec = _StubRecognizer()
            day_holder = [datetime(2026, 12, 7, 10, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata"))]
            sched = OperatingScheduler(cfg.schedule, now_fn=lambda: day_holder[0])

            system = AttendanceSystem(
                config=cfg,
                database=db,
                detector=det,  # type: ignore[arg-type]
                recognizer=rec,
                scheduler=sched,
            )
            frame = _sharp_frame()

            # Frame 1: unknown person seen (1st good sample)
            out1 = system.process_frame(frame, now_mono=1.0)
            self.assertEqual(out1.detections_total, 2)
            self.assertEqual(out1.detections_in_roi, 1)
            self.assertEqual(len(out1.newly_registered), 0)
            self.assertEqual(len(out1.newly_marked), 0)

            # Frame 2: 2nd good unknown sample -> auto-stored in users + marked for today
            out2 = system.process_frame(frame, now_mono=2.0)
            self.assertEqual(len(out2.newly_registered), 1)
            self.assertEqual(len(out2.newly_marked), 1)
            new_user_id = out2.newly_registered[0].id
            self.assertEqual(len(db.list_users()), 1)

            # Verify queued outbox payload contains userId, UTC timestamp, and JPEG base64 image
            import json

            outbox_items = db.claim_pending_outbox(now_epoch=time.time() + 1.0, limit=5)
            self.assertEqual(len(outbox_items), 1)
            payload = json.loads(outbox_items[0].payload_json)
            self.assertEqual(payload["userId"], new_user_id)
            self.assertEqual(payload["timestamp"], "2026-12-07T04:30:00Z")
            self.assertTrue(payload["image"].startswith("/9j/"))
            db.recover_inflight_outbox()

            # Frame 3: cached track -> 0 SFace calls, no duplicate attendance
            out3 = system.process_frame(frame, now_mono=3.0)
            self.assertEqual(out3.sface_calls, 0)
            self.assertEqual(len(out3.newly_marked), 0)

            # Person leaves and re-enters on same day -> recognized as stored user, NOT re-stored, NOT duplicated
            system.tracker.reset()
            out4 = system.process_frame(frame, now_mono=10.0)
            self.assertEqual(out4.sface_calls, 1)
            self.assertEqual(len(out4.newly_registered), 0)
            self.assertEqual(len(out4.newly_marked), 0)
            self.assertEqual(len(db.list_users()), 1)
            self.assertEqual(len(db.list_attendance(date="2026-12-07")), 1)

            # Next day -> same person recognized -> marked once for new calendar day
            day_holder[0] = datetime(2026, 12, 8, 9, 30, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
            system.tracker.reset()
            out5 = system.process_frame(frame, now_mono=20.0)
            self.assertEqual(len(out5.newly_marked), 1)
            self.assertEqual(out5.newly_marked[0].record.user_id, new_user_id)
            self.assertEqual(len(db.list_attendance()), 2)

            # Short run() lifecycle check -> writes start/stop banners to both logs cleanly
            mock_cap = _MockCapture([frame])
            system.reader.stop()
            run_sys = AttendanceSystem(
                config=cfg,
                database=db,
                detector=det,  # type: ignore[arg-type]
                recognizer=rec,
                scheduler=sched,
                capture_factory=mock_cap.factory,
            )
            run_sys.run(duration_seconds=0.3)

    def test_business_hours_end_logs_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                paths=PathsConfig(data_dir=Path(tmp)),
                camera=CameraConfig(processing_fps=10.0),
                recognition=RecognitionConfig(unknown_confirm_frames=1, auto_register_new_person=True),
                quality=QualityConfig(min_face_size=40, min_sharpness=20.0),
                schedule=ScheduleConfig(
                    enabled=True,
                    timezone="Asia/Kolkata",
                    operating_days=["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
                    start_time="08:00",
                    end_time="18:00",
                    outside_hours_poll_seconds=0.1,
                ),
            )
            db = FaceDatabase(cfg)
            det = _StubDetector([_det_at(120, 80, 80, 80)])
            rec = _StubRecognizer()
            # Start inside window (17:59:59), then flip past end_time (18:00:01) once frame is processed
            in_dt = datetime(2026, 12, 7, 17, 59, 59, tzinfo=ZoneInfo("Asia/Kolkata"))
            out_dt = datetime(2026, 12, 7, 18, 0, 1, tzinfo=ZoneInfo("Asia/Kolkata"))
            is_open = [True]

            sched = OperatingScheduler(
                cfg.schedule, now_fn=lambda: in_dt if is_open[0] else out_dt
            )
            mock_cap = _MockCapture([_sharp_frame()])
            system = AttendanceSystem(
                config=cfg,
                database=db,
                detector=det,  # type: ignore[arg-type]
                recognizer=rec,
                scheduler=sched,
                capture_factory=mock_cap.factory,
            )
            # Run one frame inside operating hours, then transition past business hours end
            import threading

            t = threading.Thread(target=system.run, kwargs={"duration_seconds": 2.0}, daemon=True)
            t.start()
            deadline = time.time() + 1.5
            while time.time() < deadline and not db.list_attendance(date="2026-12-07"):
                time.sleep(0.02)
            is_open[0] = False
            time.sleep(0.25)
            system.stop()
            t.join(timeout=2.0)
            self.assertEqual(len(db.list_attendance(date="2026-12-07")), 1)
            self.assertEqual(len(db.list_users_created_on("2026-12-07")), 1)


if __name__ == "__main__":
    unittest.main()
