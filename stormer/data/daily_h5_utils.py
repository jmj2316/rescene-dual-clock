"""Utilities for daily Stormer H5 shards named ``{year}{doy:03d}.h5`` (e.g. ``1979001.h5``)."""
from __future__ import annotations

import calendar
import os
import re
from datetime import date, timedelta
from typing import Tuple

_DAILY_STEM_RE = re.compile(r"^(\d{4})(\d{3})$")


def parse_daily_h5_stem(stem: str) -> Tuple[int, int]:
    """Parse ``1979001`` -> ``(1979, 1)`` (year, day-of-year)."""
    m = _DAILY_STEM_RE.match(stem.replace(".h5", ""))
    if not m:
        raise ValueError(f"Not a daily H5 stem: {stem!r}")
    return int(m.group(1)), int(m.group(2))


def daily_stem(year: int, doy: int) -> str:
    return f"{int(year)}{int(doy):03d}"


def daily_h5_path(root_dir: str, year: int, doy: int) -> str:
    return os.path.join(root_dir, f"{daily_stem(year, doy)}.h5")


def _days_in_year(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def add_calendar_days(year: int, doy: int, ndays: int) -> Tuple[int, int]:
    """Add ``ndays`` calendar days to (year, doy), clamping doy to valid range."""
    d0 = date(year, 1, 1) + timedelta(days=int(doy) - 1)
    d1 = d0 + timedelta(days=int(ndays))
    return d1.year, d1.timetuple().tm_yday


def daily_get_out_path(root_dir: str, year: int, doy: int, step_days: int) -> str:
    """Path to H5 ``step_days`` after (year, doy)."""
    y2, d2 = add_calendar_days(year, doy, step_days)
    return daily_h5_path(root_dir, y2, d2)


def parse_daily_h5_year(path: str) -> int:
    stem = os.path.splitext(os.path.basename(path))[0]
    y, _ = parse_daily_h5_stem(stem)
    return y


def max_trim_days(steps: int, list_intervals_hours, data_freq_hours: int = 24) -> int:
    """Calendar days to trim from end of shard list for multi-step training."""
    max_interval = max(int(x) for x in list_intervals_hours)
    return int(steps * max_interval // data_freq_hours)
