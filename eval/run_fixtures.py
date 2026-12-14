#!/usr/bin/env python3
"""Fixture expectations (spec Step 13/15 ACs). Needs ffmpeg + installed models. Exit non-zero on failure."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
import methods  # noqa: E402


def make(d: Path):
    subprocess.run(["bash", str(ROOT / "tests/fixtures/make_fixtures.sh"), str(d)], check=True)


def main() -> int:
    d = Path(tempfile.mkdtemp(prefix="vs-fix-"))
    make(d)
    checks = []
    r = methods.video_sense(str(d / "F3.mp4"), "why did payment fail?", 3000, plan=json.dumps({"intent": "cause", "probes": ["red error dialog"]}))
    ts = [f["t"] for f in r["frames"]]
    checks.append(("F3 cause: frame in 37-43", any(37 <= t <= 43 for t in ts)))
    checks.append(("F3 cause: >=2 frames before 37", sum(t < 37 for t in ts) >= 2))
    r = methods.video_sense(str(d / "F4.mp4"), "how many times does screen A appear?", 3000, plan=json.dumps({"intent": "count", "probes": ["color test pattern"]}))
    checks.append(("F4 count returns 2 occurrences", len(r["frames"]) == 2))
    r = methods.video_sense(str(d / "F2.mp4"), "summarize", 3000, plan=json.dumps({"intent": "summary"}))
    checks.append(("F2 summary has frames", len(r["frames"]) >= 2))
    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
