"""Operating schedule evaluator with timezone support (Asia/Kolkata default)."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Callable
from zoneinfo import ZoneInfo

from src.config import ScheduleConfig


def parse_time_str(raw: str) -> time:
    """Parse HH:MM or HH:MM:SS string into a datetime.time."""
    parts = [p.strip() for p in str(raw).split(":")]
    if len(parts) == 2:
        return time(hour=int(parts[0]), minute=int(parts[1]), second=0)
    if len(parts) == 3:
        return time(hour=int(parts[0]), minute=int(parts[1]), second=int(parts[2]))
    raise ValueError(f"Invalid time format '{raw}', expected HH:MM or HH:MM:SS.")


class OperatingScheduler:
    """Evaluates whether automated attendance should run at a given instant."""

    def __init__(
        self,
        config: ScheduleConfig,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config
        self.tz = ZoneInfo(config.timezone or "Asia/Kolkata")
        self.start_time = parse_time_str(config.start_time)
        self.end_time = parse_time_str(config.end_time)
        self._now_fn = now_fn

    def now(self) -> datetime:
        """Return current timezone-aware datetime in configured timezone."""
        if self._now_fn is not None:
            dt = self._now_fn()
            if dt.tzinfo is None:
                return dt.replace(tzinfo=self.tz)
            return dt.astimezone(self.tz)
        return datetime.now(self.tz)

    def today_str(self, dt: datetime | None = None) -> str:
        """Return YYYY-MM-DD calendar date in configured timezone."""
        cur = self.now() if dt is None else dt.astimezone(self.tz)
        return cur.strftime("%Y-%m-%d")

    def is_within_operating_hours(self, dt: datetime | None = None) -> bool:
        """Return True if scheduler is disabled or `dt` falls inside operating days/hours."""
        if not self.config.enabled:
            return True

        cur = self.now() if dt is None else (
            dt.replace(tzinfo=self.tz) if dt.tzinfo is None else dt.astimezone(self.tz)
        )
        cur_time = cur.timetz().replace(tzinfo=None)

        if self.start_time == self.end_time:
            # 24-hour window
            return True

        if self.start_time < self.end_time:
            return self.start_time <= cur_time < self.end_time

        # Overnight window (e.g. 22:00 -> 06:00)
        return cur_time >= self.start_time or cur_time < self.end_time

    def seconds_until_next_window(self, dt: datetime | None = None) -> float:
        """Compute approximate seconds until the next active operating window starts."""
        if not self.config.enabled or self.is_within_operating_hours(dt):
            return 0.0

        cur = self.now() if dt is None else (
            dt.replace(tzinfo=self.tz) if dt.tzinfo is None else dt.astimezone(self.tz)
        )
        for day_offset in range(0, 8):
            cand_date = (cur + timedelta(days=day_offset)).date()
            cand_dt = datetime.combine(cand_date, self.start_time, tzinfo=self.tz)
            delta = (cand_dt - cur).total_seconds()
            if delta > 0:
                return delta
        return float(self.config.outside_hours_poll_seconds)
