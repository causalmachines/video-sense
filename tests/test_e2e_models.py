"""Acceptance checks with the real models and ffmpeg (skipped unless `setup.py --install` has been run)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import SCRIPTS, needs_ffmpeg

HOME_MODELS = Path.home() / ".cache" / "video-sense"
VENV_PY = HOME_MODELS / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
READY = VENV_PY.exists() and (HOME_MODELS / "models").exists() and any((HOME_MODELS / "models").glob("*.verified"))
pytestmark = [needs_ffmpeg, pytest.mark.skipif(not READY, reason="models/venv not installed"), pytest.mark.slow]
FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    d = tmp_path_factory.mktemp("fx")
    assert subprocess.run(["bash", os.path.join(FIX, "make_fixtures.sh"), str(d)], capture_output=True).returncode == 0
    return d


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("cache")


def vs(fx, cache_dir, tmp_path, name, *args):
    env = {**os.environ, "VIDEO_SENSE_CACHE": str(cache_dir)}
    r = subprocess.run([str(VENV_PY), str(SCRIPTS / "video_sense.py"), str(fx / name), "--json", "--out-dir", str(tmp_path / "o"), *args],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def plan(**kw):
    return ["--plan", json.dumps(kw)]


def test_f3_cause(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F3.mp4", *plan(intent="cause", probes=["red error dialog"]))
    ts = [f["t"] for f in d["frames"]]
    assert d["confidence"]["level"] == "high"
    assert any(37 <= t <= 43 for t in ts) and sum(t < 37 for t in ts) >= 2
    anchor = [f for f in d["frames"] if f["role"] == "anchor"][0]
    assert 37 <= anchor["t"] <= 43


def test_f3_zoom(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F3.mp4", "--zoom", "00:40")
    assert len(d["frames"]) == 6 and all(35 <= f["t"] <= 45 for f in d["frames"])
    from PIL import Image
    big = sorted(d["frames"], key=lambda f: abs(f["t"] - 40))[:2]
    assert all(Image.open(f["path"]).width == 1024 for f in big)


def test_f1_events(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F1.mp4", "--debug", *plan(intent="summary"))
    ev = json.loads((tmp_path / "o" / "debug.json").read_text())["events"]
    assert len(ev) == 3 and [round(e["start"]) for e in ev] == [0, 4, 8]


def test_f4_returning_scene_and_count(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F4.mp4", "--debug", *plan(intent="count", probes=["colour bars test pattern"]))
    ev = json.loads((tmp_path / "o" / "debug.json").read_text())["events"]
    assert len(ev) == 4 and ev[2]["link"] == 0 and ev[3]["link"] == 1


def test_f2_summary_covers_every_event(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F2.mp4", "--debug", *plan(intent="summary"))
    ev = json.loads((tmp_path / "o" / "debug.json").read_text())["events"]
    assert {f["event"] for f in d["frames"]} == {e["id"] for e in ev}


def test_f5_sidecar_transcript_boost(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F5.mp4", "--question", "what is on the slide when she mentions recall?", *plan(intent="speech", probes=["slide"]))
    assert any("recall" in s["text"] for s in d["transcript"])
    assert any(abs(f["t"] - 73.5) < 2 for f in d["frames"])


def test_f10_embedded_subtitles(fx, cache_dir, tmp_path):
    d = vs(fx, cache_dir, tmp_path, "F10.mkv", "--question", "what about the deadline?", *plan(intent="speech"))
    assert any("deadline" in s["text"] for s in d["transcript"])
