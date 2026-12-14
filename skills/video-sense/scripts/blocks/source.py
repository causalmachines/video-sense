"""Source resolution (§5.11): local path first, URL second."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .types import VSExit

URL_RE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.I)


@dataclass
class Source:
    kind: str                 # "local" | "url"
    path: Path | None
    url: str | None


def resolve(source: str) -> Source:
    if URL_RE.match(source):
        return Source("url", None, source)
    p = Path(source).expanduser().resolve()
    if not p.exists():
        raise VSExit(3, f"file not found: {p}")
    if p.is_dir():
        raise VSExit(2, "expected a video file, got a directory")
    try:
        with open(p, "rb") as f:
            f.read(1)
        size = p.stat().st_size
    except OSError:
        raise VSExit(3, "file is not available locally (cloud placeholder?) — download it first") from None
    if size == 0:
        raise VSExit(3, "file is not available locally (cloud placeholder?) — download it first")
    return Source("local", p, None)
