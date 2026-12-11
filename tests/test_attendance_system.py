"""End-to-end tests for strict YAML config, camera fallback, loggers, and daily attendance."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from zoneinfo import ZoneInfo

import numpy as np
import yaml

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
from src.logger import logger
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
    def test_yaml_loading_and_strict_validation(self) -> None:
        root = Path(__file__).resolve().parent.parent
        cfg = AppConfig.from_yaml(root / "config.yaml")
        self.assertEqual(cfg.camera.source, 0)
        self.assertFalse(cfg.camera.is_rtsp)
        self.assertIn("client-app-id", cfg.api.headers)
        self.assertEqual(cfg.api.payload.fields.get("userId"), "user_id")

        ex = AppConfig.from_yaml(root / "config.example.yaml")
        self.assertIsInstance(ex.api.endpoint_url, str)
        self.assertTrue(ex.camera.is_rtsp)
        self.assertTrue(str(ex.camera.source).startswith("rtsp://"))

        self.assertEqual(set(logger.keys()), {"info", "face", "debug", "error"})

        # Missing or unknown keys must fail strictly instead of falling back silently
        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "bad.yaml"
            raw = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
            raw["recognition"]["unknown_typo_key"] = 123
            bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                AppConfig.from_yaml(bad_yaml)

            del raw["recognition"]["unknown_typo_key"]
            del raw["quality"]["min_sharpness"]
            bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                AppConfig.from_yaml(bad_yaml)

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

    def test_enrolled_person_attendance_and_unknown_not_enrolled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                paths=PathsConfig(data_dir=Path(tmp)),
                roi=ROIConfig(enabled=True, normalized=True, x1=0.2, y1=0.2, x2=0.8, y2=0.8),
                recognition=RecognitionConfig(unknown_confirm_attempts=1),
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

            out_unk = system.process_frame(frame, now_mono=1.0)
            self.assertEqual(out_unk.detections_total, 2)
            self.assertEqual(out_unk.detections_in_roi, 1)
            self.assertEqual(len(out_unk.newly_marked), 0)
            self.assertEqual(db.count_users(), 0)

            emb = np.zeros((3, 128), dtype=np.float32)
            emb[:, 0] = 1.0
            enrolled = db.enroll_user(
                user_id="7154",
                hub_id="4979",
                full_name="Alice Enrolled",
                email="alice@example.com",
                phone="9999999999",
                embeddings=emb,
                qualities=np.array([0.85, 0.88, 0.90], dtype=np.float32),
            )
            system.reload_gallery()
            system.tracker.reset()

            out1 = system.process_frame(frame, now_mono=2.0)
            self.assertEqual(len(out1.newly_marked), 1)
            self.assertEqual(out1.newly_marked[0].record.user_id, enrolled.user_id)

            pending = db.claim_pending_auth_api(now_epoch=time.time() + 1.0, limit=5)
            self.assertEqual(len(pending), 1)
            payload = json.loads(pending[0].api_payload)
            self.assertEqual(payload["userId"], 7154)
            self.assertEqual(payload["timestamp"], "2026-12-07T04:30:00Z")
            self.assertTrue(payload["image"].startswith("/9j/"))
            db.recover_inflight_auth_api()

            out2 = system.process_frame(frame, now_mono=3.0)
            self.assertEqual(out2.sface_calls, 0)
            self.assertEqual(len(out2.newly_marked), 0)

            system.tracker.reset()
            out3 = system.process_frame(frame, now_mono=10.0)
            self.assertEqual(out3.sface_calls, 1)
            self.assertEqual(len(out3.newly_marked), 0)
            self.assertEqual(len(db.list_auth_logs(date="2026-12-07")), 1)

            day_holder[0] = datetime(2026, 12, 8, 9, 30, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
            system.tracker.reset()
            out4 = system.process_frame(frame, now_mono=20.0)
            self.assertEqual(len(out4.newly_marked), 1)
            self.assertEqual(out4.newly_marked[0].record.user_id, "7154")
            self.assertEqual(len(db.list_auth_logs()), 2)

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
            emb = np.zeros((3, 128), dtype=np.float32)
            emb[:, 0] = 1.0
            db.enroll_user(
                user_id="7154",
                hub_id="4979",
                full_name="Alice Summary",
                email="alice@example.com",
                phone="9999999999",
                embeddings=emb,
                qualities=np.array([0.85, 0.88, 0.90], dtype=np.float32),
            )
            det = _StubDetector([_det_at(120, 80, 80, 80)])
            rec = _StubRecognizer()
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

            t = threading.Thread(target=system.run, kwargs={"duration_seconds": 2.0}, daemon=True)
            t.start()
            deadline = time.time() + 1.5
            while time.time() < deadline and not db.list_auth_logs(date="2026-12-07"):
                time.sleep(0.02)
            is_open[0] = False
            time.sleep(0.25)
            system.stop()
            t.join(timeout=2.0)
            self.assertEqual(len(db.list_auth_logs(date="2026-12-07")), 1)


if __name__ == "__main__":
    unittest.main()
