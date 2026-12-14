"""Time phrases and --start/--end parsing."""
from __future__ import annotations

import re

_CLOCK = r"(\d{1,2}:\d{2}:\d{2}|\d{1,3}:\d{2}|\d+h\d+m\d+s|\d+m\d+s|\d+m|\d+s|\d+(?:\.\d+)?)"
POINT_HALF = 5.0


def parse_time(s: str) -> float:
    s = s.strip().lower()
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", s)
    if m and any(m.groups()):
        h, mi, se = m.groups()
        return int(h or 0) * 3600 + int(mi or 0) * 60 + float(se or 0)
    parts = s.split(":")
    if all(re.fullmatch(r"\d+(\.\d+)?", p) for p in parts) and 2 <= len(parts) <= 3:
        v = 0.0
        for p in parts:
            v = v * 60 + float(p)
        return v
    raise ValueError(f"bad time: {s!r}")


def _num_unit(n: str, unit: str) -> float:
    return float(n) * (60 if unit.startswith("min") else 1)


def find_range(q: str, duration: float | None = None) -> tuple[float, float] | None:
    q = q.lower()
    m = re.search(rf"(?:between|from)\s+{_CLOCK}\s+(?:and|to|until)\s+{_CLOCK}", q)
    if m:
        a, b = parse_time(m.group(1)), parse_time(m.group(2))
        return (min(a, b), max(a, b)) if a != b else None
    m = re.search(r"first\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)\b", q)
    if m:
        return (0.0, _num_unit(m.group(1), "min" if m.group(2).startswith("m") else "s"))
    if duration is not None:
        m = re.search(r"last\s+(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)\b", q)
        if m:
            n = _num_unit(m.group(1), "min" if m.group(2).startswith("m") else "s")
            return (max(0.0, duration - n), duration)
        if re.search(r"\blast minute\b", q):
            return (max(0.0, duration - 60), duration)
    m = re.search(rf"(?:\bat|\baround|\bnear)\s+{_CLOCK}", q)
    if m:
        try:
            t = parse_time(m.group(1))
        except ValueError:
            return None
        return (max(0.0, t - POINT_HALF), t + POINT_HALF)
    return None
