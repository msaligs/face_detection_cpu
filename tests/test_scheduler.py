"""Unit tests for operating hours scheduler with Asia/Kolkata timezone."""

from __future__ import annotations

from datetime import datetime
import unittest
from zoneinfo import ZoneInfo

from src.config import ScheduleConfig
from src.scheduler import OperatingScheduler


IST = ZoneInfo("Asia/Kolkata")


class TestOperatingScheduler(unittest.TestCase):
    def test_daytime_schedule_and_days(self) -> None:
        sched = OperatingScheduler(
            ScheduleConfig(
                enabled=True,
                timezone="Asia/Kolkata",
                operating_days=["mon", "tue", "wed", "thu", "fri"],
                start_time="08:30",
                end_time="18:00",
            )
        )
        # Monday 2026-12-07 08:30 IST -> active
        self.assertTrue(sched.is_within_operating_hours(datetime(2026, 12, 7, 8, 30, tzinfo=IST)))
        # Monday 2026-12-07 08:29 IST -> inactive
        self.assertFalse(sched.is_within_operating_hours(datetime(2026, 12, 7, 8, 29, tzinfo=IST)))
        # Monday 2026-12-07 18:00 IST -> end exclusive -> inactive
        self.assertFalse(sched.is_within_operating_hours(datetime(2026, 12, 7, 18, 0, tzinfo=IST)))
        # Sunday 2026-12-06 12:00 IST -> weekend -> inactive
        self.assertFalse(sched.is_within_operating_hours(datetime(2026, 12, 6, 12, 0, tzinfo=IST)))

        # UTC instant converted to IST: 03:30 UTC == 09:00 IST on Monday
        utc_dt = datetime(2026, 12, 7, 3, 30, tzinfo=ZoneInfo("UTC"))
        self.assertTrue(sched.is_within_operating_hours(utc_dt))
        self.assertEqual(sched.today_str(utc_dt), "2026-12-07")

    def test_overnight_window_and_disabled(self) -> None:
        sched = OperatingScheduler(
            ScheduleConfig(
                enabled=True,
                timezone="Asia/Kolkata",
                operating_days=["mon"],
                start_time="22:00",
                end_time="06:00",
            )
        )
        # Monday 23:00 -> active
        self.assertTrue(sched.is_within_operating_hours(datetime(2026, 12, 7, 23, 0, tzinfo=IST)))
        # Tuesday 05:00 (belongs to Monday overnight shift) -> active
        self.assertTrue(sched.is_within_operating_hours(datetime(2026, 12, 8, 5, 0, tzinfo=IST)))
        # Tuesday 07:00 -> inactive
        self.assertFalse(sched.is_within_operating_hours(datetime(2026, 12, 8, 7, 0, tzinfo=IST)))

        always = OperatingScheduler(ScheduleConfig(enabled=False))
        self.assertTrue(always.is_within_operating_hours(datetime(2026, 12, 6, 2, 0, tzinfo=IST)))


if __name__ == "__main__":
    unittest.main()
