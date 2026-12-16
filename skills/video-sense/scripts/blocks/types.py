from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Cand:
    i: int
    t: float
    thumb: str
    src: str                 # "dense"
    event: int = -1


@dataclass
class Event:
    id: int
    start: float
    end: float
    cands: list[int]
    reps: list[int]
    link: int = -1
    rel: float = 0.0
    z: float = 0.0
    boost: float = 0.0


@dataclass
class Pick:
    t: float
    event: int
    tier: str                # "S" | "M" | "L"
    role: str                # "primary" | "context" | "coverage" | "anchor" | "zoom"
    why: str
    score: float = 0.0
    path: str = ""
    width: int = 0           # long side chosen by the text check; 0: use the tier size


@dataclass
class Plan:
    intent: str
    probes: list[str] = field(default_factory=list)
    relation: str | None = None
    anchor_window_s: float = 30.0
    time_range: tuple[float, float] | None = None
    detail: str = "normal"
    budget_tokens: int = 3000
    sub_plans: list["Plan"] = field(default_factory=list)
    source: str = "claude"   # "claude" | "fallback"
    notes: list[str] = field(default_factory=list)


class VSExit(Exception):
    """Fatal condition carrying a CLI exit code (§5.1)."""

    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code, self.msg = code, msg


def mmss(t: float) -> str:
    t = max(0, int(round(t)))
    return f"{t // 60:02d}:{t % 60:02d}" if t < 3600 else f"{t // 3600}:{(t % 3600) // 60:02d}:{t % 60:02d}"
