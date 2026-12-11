"""Unit tests for the 2-table SQLite schema (`users`, `auth_logs`) and daily dedup."""

from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

from src.config import AppConfig, PathsConfig
from src.database import FaceDatabase, UserAlreadyExistsError


class TestAttendanceDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.cfg = AppConfig(paths=PathsConfig(data_dir=Path(self._tmp.name)))
        self.db = FaceDatabase(self.cfg)
        self.user = self.db.enroll_user(
            user_id="6990",
            hub_id="4979",
            full_name="Alice Test",
            email="alice@example.com",
            phone="9999999999",
            embeddings=np.ones((3, 128), dtype=np.float32),
            qualities=np.array([0.85, 0.85, 0.85], dtype=np.float32),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_only_two_tables_exist_and_user_id_is_external(self) -> None:
        with contextlib.closing(sqlite3.connect(str(self.cfg.paths.db_path))) as conn:
            tables = {
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
        self.assertEqual(tables, {"users", "auth_logs"})
        self.assertEqual(self.user.user_id, "6990")
        self.assertEqual(self.user.hub_id, "4979")

        with self.assertRaises(UserAlreadyExistsError):
            self.db.enroll_user(
                user_id="6990",
                hub_id="4979",
                full_name="Duplicate User",
                email="dup@example.com",
                phone="8888888888",
                embeddings=np.ones((3, 128), dtype=np.float32),
                qualities=np.array([0.85, 0.85, 0.85], dtype=np.float32),
                mode="create",
            )

    def test_once_per_day_dedup_and_unique_constraint(self) -> None:
        r1 = self.db.mark_attendance(
            user_id=self.user.user_id,
            hub_id=self.user.hub_id,
            full_name=self.user.full_name,
            auth_date="2026-12-07",
            timestamp="2026-12-07T09:15:00+05:30",
            camera_id="cam-01",
            similarity=0.65,
            user_email=self.user.email,
            user_phone=self.user.phone,
        )
        self.assertTrue(r1.created)
        self.assertFalse(r1.duplicate)
        self.assertEqual(r1.record.status, "authenticated")
        self.assertEqual(r1.record.api_status, "pending")

        r2 = self.db.mark_attendance(
            user_id=self.user.user_id,
            hub_id=self.user.hub_id,
            full_name=self.user.full_name,
            auth_date="2026-12-07",
            timestamp="2026-12-07T14:30:00+05:30",
            camera_id="cam-01",
            similarity=0.70,
            user_email=self.user.email,
            user_phone=self.user.phone,
        )
        self.assertFalse(r2.created)
        self.assertTrue(r2.duplicate)
        self.assertEqual(r2.record.id, r1.record.id)
        self.assertEqual(len(self.db.list_auth_logs(date="2026-12-07")), 1)
        self.assertEqual(self.db.get_api_delivery_summary()["total"], 1)

        with contextlib.closing(sqlite3.connect(str(self.cfg.paths.db_path))) as conn:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO auth_logs (
                        user_id, hub_id, full_name, status, similarity,
                        timestamp, auth_date, camera_id, updated_at
                    ) VALUES (?, ?, ?, 'authenticated', ?, ?, ?, ?, ?)
                    """,
                    (
                        self.user.user_id,
                        self.user.hub_id,
                        self.user.full_name,
                        0.60,
                        "2026-12-07T15:00:00+05:30",
                        "2026-12-07",
                        "cam-01",
                        "2026-12-07T15:00:00+05:30",
                    ),
                )

        db_restarted = FaceDatabase(self.cfg)
        self.assertEqual(db_restarted.get_marked_user_ids_for_date("2026-12-07"), {"6990"})

        r3 = db_restarted.mark_attendance(
            user_id=self.user.user_id,
            hub_id=self.user.hub_id,
            full_name=self.user.full_name,
            auth_date="2026-12-08",
            timestamp="2026-12-08T09:05:00+05:30",
            camera_id="cam-01",
            similarity=0.62,
            user_email=self.user.email,
            user_phone=self.user.phone,
        )
        self.assertTrue(r3.created)
        self.assertEqual(len(db_restarted.list_auth_logs()), 2)


if __name__ == "__main__":
    unittest.main()
