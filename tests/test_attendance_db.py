"""Unit tests for SQLite persistent daily attendance deduplication and auto-registration."""

from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from src.config import AppConfig, PathsConfig
from src.database import FaceDatabase


class TestAttendanceDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = AppConfig(paths=PathsConfig(data_dir=Path(self._tmp.name)))
        self.db = FaceDatabase(self.cfg)
        self.user = self.db.enroll_user(
            full_name="Alice Test",
            embeddings=np.ones((3, 128), dtype=np.float32),
            qualities=np.array([0.85, 0.85, 0.85], dtype=np.float32),
            source_type="video",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_once_per_day_dedup_and_unique_constraint(self) -> None:
        r1 = self.db.mark_daily_attendance(
            user_id=self.user.id,
            full_name=self.user.fullName,
            attendance_date="2026-12-07",
            marked_at="2026-12-07T09:15:00+05:30",
            auth_time="09:15:00",
            camera_id="cam-01",
            similarity=0.65,
            endpoint_url="http://127.0.0.1:9000/att",
        )
        self.assertTrue(r1.created)
        self.assertFalse(r1.duplicate)
        self.assertIsNotNone(r1.outbox_id)
        self.assertIsNotNone(r1.record.auth_log_id)

        r2 = self.db.mark_daily_attendance(
            user_id=self.user.id,
            full_name=self.user.fullName,
            attendance_date="2026-12-07",
            marked_at="2026-12-07T14:30:00+05:30",
            auth_time="14:30:00",
            camera_id="cam-01",
            similarity=0.70,
            endpoint_url="http://127.0.0.1:9000/att",
        )
        self.assertFalse(r2.created)
        self.assertTrue(r2.duplicate)
        self.assertEqual(r2.record.id, r1.record.id)
        self.assertEqual(len(self.db.list_attendance(date="2026-12-07")), 1)
        self.assertEqual(self.db.get_outbox_summary()["total"], 1)

        with contextlib.closing(sqlite3.connect(str(self.cfg.paths.db_path))) as conn:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO attendance_records (
                        user_id, full_name, attendance_date, marked_at, camera_id,
                        similarity, confidence_state, idempotency_key, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.user.id,
                        self.user.fullName,
                        "2026-12-07",
                        "2026-12-07T15:00:00+05:30",
                        "cam-01",
                        0.6,
                        "CONFIRMED",
                        "different-key",
                        "2026-12-07T15:00:00+05:30",
                    ),
                )

        db_restarted = FaceDatabase(self.cfg)
        self.assertEqual(db_restarted.get_marked_user_ids_for_date("2026-12-07"), {self.user.id})

        r3 = db_restarted.mark_daily_attendance(
            user_id=self.user.id,
            full_name=self.user.fullName,
            attendance_date="2026-12-08",
            marked_at="2026-12-08T09:05:00+05:30",
            auth_time="09:05:00",
            camera_id="cam-01",
            similarity=0.62,
            endpoint_url="http://127.0.0.1:9000/att",
        )
        self.assertTrue(r3.created)
        self.assertEqual(len(db_restarted.list_attendance()), 2)


if __name__ == "__main__":
    unittest.main()
