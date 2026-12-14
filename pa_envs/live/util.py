"""Small helpers shared by the core of the event-driven layer and by plugins (imports neither runtime nor judge,
so plugins can use it freely)."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any


def stamp(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%a %Y-%m-%d %H:%M")


def norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().casefold()


def hm(s: Any) -> str | None:
    m = re.fullmatch(r"\s*(\d{1,2})[:.h](\d{2})(?::00)?\s*", str(s or ""))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def date(s: Any) -> str | None:
    m = re.fullmatch(r"\s*(\d{4})-(\d{2})-(\d{2})(?:[ T]00:00(?::00)?)?\s*", str(s or ""))
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def money(x: Any) -> float:
    """"$1,234.50", "84.6" -> two decimals; raises ValueError / TypeError when it is not a number (the tool turns that
    into an error result)."""
    return round(float(str(x).replace("$", "").replace(",", "").strip()), 2)


def re_all(pats: list[str], text: str) -> bool:
    return all(re.search(p, text or "", re.I) for p in pats)


__all__ = ["stamp", "norm", "hm", "date", "money", "re_all"]
