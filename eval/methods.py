"""Frame-selection methods compared in the evaluation (spec §6 Step 19.1)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "skills/video-sense/scripts"))

from blocks.budget import tier_tokens  # noqa: E402

SCRIPT = ROOT / "skills/video-sense/scripts/video_sense.py"


def k_for(budget: int, w: int, h: int) -> int:
    return max(1, budget // tier_tokens("M", w, h))


def uniform_times(duration: float, k: int) -> list[float]:
    return [(i + 0.5) * duration / k for i in range(k)]


def thin_evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    return [items[round(i * (len(items) - 1) / max(1, k - 1))] for i in range(k)] if k > 1 else [items[len(items) // 2]]


def uniform(src: str, duration: float, w: int, h: int, budget: int) -> list[float]:
    return uniform_times(duration, k_for(budget, w, h))


def claude_video_frames(src: str, budget: int, w: int, h: int, watch_py: Path) -> list[float]:
    """Run claude-video's watch.py (balanced) and thin the frame timestamps it reports to k."""
    import re
    out = subprocess.run([sys.executable, str(watch_py), src, "--detail", "balanced"], capture_output=True, text=True).stdout
    ts = [int(m) * 60 + int(s) for m, s in re.findall(r"t=(\d+):(\d{2})", out)]
    return thin_evenly(sorted(set(ts)), k_for(budget, w, h))


def video_sense(src: str, question: str, budget: int, plan: str | None = None, extra: tuple = ()) -> dict:
    import json
    cmd = [sys.executable, str(SCRIPT), src, "--question", question, "--budget", str(budget), "--json", *extra]
    if plan:
        cmd += ["--plan", plan]
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


# ablations (§19.1): produced by flags/params rather than separate code paths
def video_sense_norouter(src, question, budget):
    return video_sense(src, question, budget, plan=__import__("json").dumps({"intent": "locate", "probes": [question[:80]]}))


def video_sense_noprobes(src, question, budget):
    return video_sense(src, question, budget)           # fallback router: probes = raw question
