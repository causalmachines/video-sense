"""End-to-end checks that need ffmpeg (skipped otherwise). Fixtures come from tests/fixtures/make_fixtures.sh."""
import json
import os
import shutil
import subprocess
import sys

import pytest

from conftest import SCRIPTS, needs_ffmpeg

pytestmark = needs_ffmpeg
FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="session")
def fixtures(tmp_path_factory):
    d = tmp_path_factory.mktemp("fix")
    r = subprocess.run(["bash", os.path.join(FIX, "make_fixtures.sh"), str(d)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return d


def vs(fixtures, tmp_path, *args, source="F1.mp4"):
    env = {**os.environ, "VIDEO_SENSE_CACHE": str(tmp_path / "cache"), "HOME": str(tmp_path), "USERPROFILE": str(tmp_path),
           "VIDEO_SENSE_NO_REEXEC": "1"}
    src = str(fixtures / source) if not os.path.isabs(source) else source
    return subprocess.run([sys.executable, str(SCRIPTS / "video_sense.py"), src, *args], capture_output=True, text=True, env=env)


def test_json_report_without_models(fixtures, tmp_path):
    r = vs(fixtures, tmp_path, "--json", "--question", "summarize", "--out-dir", str(tmp_path / "o"))
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["frames"] and all(os.path.getsize(f["path"]) > 1024 for f in d["frames"])
    assert d["tokens"]["images"] <= d["tokens"]["budget"]
    assert "events approximated" in " ".join(d["notes"])             # no models installed -> fail-open


def test_exit_codes(fixtures, tmp_path):
    assert vs(fixtures, tmp_path, source=str(tmp_path / "missing.mp4")).returncode == 3
    assert vs(fixtures, tmp_path, source=str(tmp_path)).returncode == 2
    assert vs(fixtures, tmp_path, source=str(fixtures / "F12.m4a")).returncode == 4
    assert vs(fixtures, tmp_path, "--budget", "5").returncode == 2


def test_second_run_is_cached_and_deterministic(fixtures, tmp_path):
    a = json.loads(vs(fixtures, tmp_path, "--json", "--question", "what is at 0:05", "--out-dir", str(tmp_path / "a")).stdout)
    b = json.loads(vs(fixtures, tmp_path, "--json", "--question", "what is at 0:05", "--out-dir", str(tmp_path / "b")).stdout)
    assert not a["index"]["cached"] and b["index"]["cached"]
    assert [(f["t"], f["tier"]) for f in a["frames"]] == [(f["t"], f["tier"]) for f in b["frames"]]


def test_moved_file_reuses_index(fixtures, tmp_path):
    vs(fixtures, tmp_path, "--json")
    moved = tmp_path / "elsewhere.mp4"
    shutil.copyfile(fixtures / "F1.mp4", moved)
    assert json.loads(vs(fixtures, tmp_path, "--json", source=str(moved)).stdout)["index"]["cached"]


def test_portrait_rotation_and_unicode_name(fixtures, tmp_path):
    r = vs(fixtures, tmp_path, "--json", source=str(fixtures / "my clip – été.mov"))
    assert r.returncode == 0, r.stderr
    from PIL import Image
    im = Image.open(json.loads(r.stdout)["frames"][0]["path"])
    assert im.height > im.width


def test_zoom_returns_six_frames_near_target(fixtures, tmp_path):
    d = json.loads(vs(fixtures, tmp_path, "--json", "--zoom", "00:40", source="F3.mp4").stdout)
    assert len(d["frames"]) >= 5 and all(35 <= f["t"] <= 45 for f in d["frames"])


def test_source_dir_never_written(fixtures, tmp_path):
    before = sorted(p.name for p in fixtures.iterdir())
    vs(fixtures, tmp_path, "--json")
    assert sorted(p.name for p in fixtures.iterdir()) == before


def test_stdlib_fallback(fixtures, tmp_path):
    env = {**os.environ, "VIDEO_SENSE_CACHE": str(tmp_path / "c"), "VIDEO_SENSE_FORCE_STDLIB": "1", "HOME": str(tmp_path),
           "USERPROFILE": str(tmp_path), "VIDEO_SENSE_NO_REEXEC": "1"}
    r = subprocess.run([sys.executable, str(SCRIPTS / "video_sense.py"), str(fixtures / "F1.mp4"), "--json", "--out-dir", str(tmp_path / "o")],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d["frames"] and "question-aware mode off" in " ".join(d["notes"])
