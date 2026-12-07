"""Operating schedule evaluator with timezone support (Asia/Kolkata default)."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Callable
from zoneinfo import ZoneInfo

from src.config import ScheduleConfig


_DAY_MAP: dict[str, int] = {
    "mon": 0,
    "monday": 0,
    "0": 0,
    "tue": 1,
    "tuesday": 1,
    "1": 1,
    "wed": 2,
    "wednesday": 2,
    "2": 2,
    "thu": 3,
    "thursday": 3,
    "3": 3,
    "fri": 4,
    "friday": 4,
    "4": 4,
    "sat": 5,
    "saturday": 5,
    "5": 5,
    "sun": 6,
    "sunday": 6,
    "6": 6,
}


def parse_time_str(raw: str) -> time:
    """Parse HH:MM or HH:MM:SS string into a datetime.time."""
    parts = [p.strip() for p in str(raw).split(":")]
    if len(parts) == 2:
        return time(hour=int(parts[0]), minute=int(parts[1]), second=0)
    if len(parts) == 3:
        return time(hour=int(parts[0]), minute=int(parts[1]), second=int(parts[2]))
    raise ValueError(f"Invalid time format '{raw}', expected HH:MM or HH:MM:SS.")


def parse_operating_days(days: list[str | int]) -> set[int]:
    """Normalize weekday names or numbers (0=Mon..6=Sun) into weekday ints."""
    result: set[int] = set()
    for d in days:
        key = str(d).strip().lower()
        if key not in _DAY_MAP:
            raise ValueError(f"Unsupported operating day '{d}'.")
        result.add(_DAY_MAP[key])
    return result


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
        self.operating_days = parse_operating_days(config.operating_days)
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
        if not self.operating_days:
            return False

        cur = self.now() if dt is None else (
            dt.replace(tzinfo=self.tz) if dt.tzinfo is None else dt.astimezone(self.tz)
        )
        cur_time = cur.timetz().replace(tzinfo=None)
        wd = cur.weekday()

        if self.start_time == self.end_time:
            # 24-hour window on operating days
            return wd in self.operating_days

        if self.start_time < self.end_time:
            return wd in self.operating_days and (self.start_time <= cur_time < self.end_time)

        # Overnight window (e.g. 22:00 -> 06:00)
        prev_wd = (wd - 1) % 7
        return (wd in self.operating_days and cur_time >= self.start_time) or (
            prev_wd in self.operating_days and cur_time < self.end_time
        )

    def seconds_until_next_window(self, dt: datetime | None = None) -> float:
        """Compute approximate seconds until the next active operating window starts."""
        if not self.config.enabled or self.is_within_operating_hours(dt):
            return 0.0
        if not self.operating_days:
            return float("inf")

        cur = self.now() if dt is None else (
            dt.replace(tzinfo=self.tz) if dt.tzinfo is None else dt.astimezone(self.tz)
        )
        for day_offset in range(0, 8):
            cand_date = (cur + timedelta(days=day_offset)).date()
            if cand_date.weekday() not in self.operating_days:
                continue
            cand_dt = datetime.combine(cand_date, self.start_time, tzinfo=self.tz)
            delta = (cand_dt - cur).total_seconds()
            if delta > 0:
                return delta
        return float(self.config.outside_hours_poll_seconds)
