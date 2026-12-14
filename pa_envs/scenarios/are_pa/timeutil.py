"""Time utilities. All ARE apps use UTC time semantics (CalendarApp._parse_datetime uses replace(tzinfo=utc)),
so all parsing, formatting and comparison here is explicitly UTC and never depends on the process's local time zone.

An earlier verifier used datetime.strptime(s).timestamp(), which goes through the local time zone: on a UTC+8
machine gold was wrongly judged False and the no-op wrongly judged True, without any error. The unit test
tests/test_timezone.py pins this down.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

UTC = timezone.utc
FMT = "%Y-%m-%d %H:%M:%S"  # same as ARE calendar.DATETIME_FORMAT


def parse_utc(s: str) -> float:
    """'YYYY-MM-DD HH:MM:SS' (taken as UTC) → POSIX timestamp."""
    return datetime.strptime(s, FMT).replace(tzinfo=UTC).timestamp()


def to_dt(s: str) -> datetime:
    return datetime.strptime(s, FMT).replace(tzinfo=UTC)


def fmt_utc(x: float | datetime) -> str:
    if isinstance(x, datetime):
        if x.tzinfo is None:
            raise ValueError("refusing to format a naive datetime; a UTC tzinfo is required")
        return x.astimezone(UTC).strftime(FMT)
    return datetime.fromtimestamp(x, tz=UTC).strftime(FMT)


def human_day(d: datetime) -> str:
    """'Thursday, October 15, 2026'"""
    return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}, {d.year}"


def short_day(d: datetime) -> str:
    """'Thursday, October 15'"""
    return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}"


def human_time(d: datetime, style: str = "12h") -> str:
    if style == "24h":
        return d.strftime("%H:%M")
    h = d.hour % 12 or 12
    ap = "AM" if d.hour < 12 else "PM"
    return f"{h}:{d.minute:02d} {ap}" if d.minute else f"{h} {ap}"


def day_phrase(now: datetime, d: datetime, rng) -> str:
    """Phrase relative to now: tomorrow may be written as 'tomorrow'; otherwise an absolute date is given (one of
    two spellings, at random)."""
    delta = (d.date() - now.date()).days
    if delta == 1 and rng.random() < 0.5:
        return "tomorrow"
    if rng.random() < 0.5:
        return f"on {human_day(d)}"
    return f"on {d.strftime('%Y-%m-%d')}"


def time_regex(d: datetime) -> str:
    """Regex that matches a mention of a clock time in text: 24-hour 16:00 / 16h00, or 12-hour 4pm / 4:00 PM / 4 p.m.

    A 12-hour spelling without am/pm is not accepted (4:00 would be confused with 14:00); a morning time such as
    9:30 is covered by the 24-hour branch.
    """
    h24, mm = d.hour, f"{d.minute:02d}"
    h12 = d.hour % 12 or 12
    ap = "a" if d.hour < 12 else "p"
    pats = [rf"(?<!\d)0?{h24}[:h]{mm}(?!\d)"]
    if d.minute == 0:
        pats.append(rf"(?<!\d){h12}(?::00)?\s*{ap}\.?\s*m\b\.?")
    else:
        pats.append(rf"(?<!\d){h12}:{mm}\s*{ap}\.?\s*m\b\.?")
    return "|".join(f"(?:{p})" for p in pats)


def amount_regex(value: int) -> str:
    """12400 → matches 12,400 / 12400 / 12 400 / 12,400.00 (must not be directly adjacent to other digits)."""
    s = f"{value:,}"
    body = s.replace(",", r"[,\s]?")
    return rf"(?<![\d.]){body}(?:\.00)?(?!\d)"


def date_regex(d: datetime) -> str:
    """Matches 2026-11-03 / November 3 / Nov 3 / 3 November / 11/03."""
    mon, mon3, day = d.strftime("%B"), d.strftime("%b"), d.day
    pats = [
        d.strftime("%Y-%m-%d"),
        rf"(?:{mon}|{mon3})\.?\s+0?{day}(?!\d)",
        rf"(?<!\d)0?{day}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{mon}|{mon3})",
        rf"(?<!\d)0?{d.month}/0?{day}(?!\d)",
    ]
    return "|".join(f"(?:{p})" for p in pats)


def literal_regex(s: str) -> str:
    return rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])"


def day_start(d: datetime) -> datetime:
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def add_minutes(d: datetime, m: int) -> datetime:
    return d + timedelta(minutes=m)
