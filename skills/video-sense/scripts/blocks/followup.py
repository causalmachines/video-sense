from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .types import Pick, Plan


def save_last_answer(index_dir: Path, plan: Plan, picks: list[Pick]) -> None:
    try:
        (index_dir / "last_answer.json").write_text(json.dumps({"plan": asdict(plan), "picks": [asdict(p) for p in picks]}), encoding="utf-8")
    except OSError:
        pass


def load_last_answer(index_dir: Path) -> dict | None:
    try:
        return json.loads((index_dir / "last_answer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def target_time(last: dict | None) -> float | None:
    if not last or not last.get("picks"):
        return None
    best = max(last["picks"], key=lambda p: (p.get("score", 0.0), -p["t"]))
    return float(best["t"])
