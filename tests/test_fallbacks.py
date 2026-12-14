"""Pipeline wiring without ffmpeg/models: candidates + probe are stubbed; frames fall back to thumbnails (§5.9)."""
import json
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import video_sense as vs
from blocks import cache, candidates, extract, models, probe
from blocks.types import Cand


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_SENSE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("VIDEO_SENSE_MODEL_DIR", str(tmp_path / "nomodels"))
    models.load.cache_clear()
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"0" * 5000)
    info = {"duration": 60.0, "width": 1280, "height": 720, "fps": 30.0, "start_time": 0.0, "has_audio": False, "codec": "h264"}
    monkeypatch.setattr(probe, "probe", lambda p: info)
    monkeypatch.setattr(cache.pr, "probe", lambda p: info)
    monkeypatch.setattr(probe, "subtitle_streams", lambda p: [])

    def fake_build(src, out_dir, inf, start=0.0, end=None, hwaccel=False, max_cands=600):
        (out_dir / "thumbs").mkdir(parents=True, exist_ok=True)
        cands = []
        for i in range(60):
            Image.new("RGB", (320, 180), (i * 4 % 255, 20, 20)).save(out_dir / "thumbs" / f"c_{i:06d}.jpg", quality=95)
            cands.append(Cand(i, float(i), f"thumbs/c_{i:06d}.jpg", "dense"))
        return cands, np.arange(60, dtype=np.float32)

    monkeypatch.setattr(cache, "build_candidates", fake_build)
    return tmp_path, media


def run(media, tmp, *argv):
    args = vs.parse_args([str(media), "--out-dir", str(tmp / "out"), *argv])
    from blocks.source import resolve
    from config import get_config
    return args, resolve(str(media)), get_config()


def test_full_run_without_models_fails_open(env, capsys):
    tmp, media = env
    args, src, cfg = run(media, tmp, "--question", "why did it fail?", "--json")
    assert vs.run_full(args, src, cfg) == 0
    d = json.loads(capsys.readouterr().out)
    notes = " ".join(d["notes"])
    assert "events approximated" in notes and "no visual relevance" in notes and "low confidence" in notes
    assert d["frames"] and d["tokens"]["images"] <= d["tokens"]["budget"]
    assert all(Path(f["path"]).stat().st_size > 1024 for f in d["frames"])      # thumbnails stood in for ffmpeg


def test_second_run_cached_and_deterministic(env, capsys):
    tmp, media = env
    outs = []
    for _ in range(2):
        args, src, cfg = run(media, tmp, "--question", "summarize", "--json")
        vs.run_full(args, src, cfg)
        outs.append(json.loads(capsys.readouterr().out))
    assert outs[0]["index"]["cached"] is False and outs[1]["index"]["cached"] is True
    assert [(f["t"], f["tier"]) for f in outs[0]["frames"]] == [(f["t"], f["tier"]) for f in outs[1]["frames"]]


def test_plan_followup_and_zoom(env, capsys):
    tmp, media = env
    args, src, cfg = run(media, tmp, "--plan", '{"intent":"window","time_range":[10,20]}', "--json")
    vs.run_full(args, src, cfg)
    first = json.loads(capsys.readouterr().out)
    assert all(10 <= f["t"] <= 20 for f in first["frames"])
    args, src, cfg = run(media, tmp, "--question", "zoom in on that part", "--json")
    vs.run_full(args, src, cfg)
    assert json.loads(capsys.readouterr().out)["plan"]["intent"] == "followup"
    args, src, cfg = run(media, tmp, "--zoom", "00:40", "--json")
    vs.run_full(args, src, cfg)
    z = json.loads(capsys.readouterr().out)
    assert len(z["frames"]) >= 4 and all(35 <= f["t"] <= 45 for f in z["frames"])


def test_markdown_stdout_and_privacy_once(env, capsys):
    tmp, media = env
    args, src, cfg = run(media, tmp, "--question", "summarize")
    vs.run_full(args, src, cfg)
    first = capsys.readouterr().out
    assert first.startswith("# video-sense report") and "processed entirely on this machine" in first
    vs.run_full(args, src, cfg)
    assert "processed entirely on this machine" not in capsys.readouterr().out


def test_multi_plan(env, capsys):
    tmp, media = env
    plan = json.dumps({"intent": "multi", "sub_plans": [{"intent": "locate", "probes": ["finished dish on a plate"]}, {"intent": "steps"}]})
    args, src, cfg = run(media, tmp, "--plan", plan, "--json")
    assert vs.run_full(args, src, cfg) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["plan"]["intent"] == "multi" and d["frames"]
    ts = [f["t"] for f in d["frames"]]
    assert all(b - a >= 1.0 for a, b in zip(ts, ts[1:]))


def test_exit_codes_without_ffmpeg(tmp_path, capsys):
    assert vs.main([str(tmp_path / "nope.mp4")]) == 3
    assert vs.main([str(tmp_path)]) == 2
    assert vs.main([str(tmp_path / "x"), "--budget", "5"]) == 2


def test_extract_fails_open_when_ffmpeg_missing(tmp_path, monkeypatch):
    from blocks.types import Pick
    monkeypatch.setattr(extract.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    th = tmp_path / "t.jpg"
    Image.new("RGB", (320, 180)).save(th)
    p = Pick(t=3.0, event=0, tier="L", role="primary", why="")
    notes = extract.extract(Path("x"), [p], tmp_path / "o", lambda _p: str(th), 1280, 720)
    assert p.tier == "S" and Path(p.path).exists() and "from thumbnail" in notes[0]
