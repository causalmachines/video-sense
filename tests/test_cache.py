import json
import os

import numpy as np

from blocks import cache, params


def test_params_hash_depends_only_on_index_params(monkeypatch):
    h = params.params_hash()
    monkeypatch.setattr(params, "MMR_LAMBDA", 0.5)
    assert params.params_hash() == h
    monkeypatch.setattr(params, "SEG_K_MAD", 4.0)
    assert params.params_hash() != h


def test_local_key_reads_edges_only(tmp_path):
    a = tmp_path / "a.bin"
    a.write_bytes(os.urandom(3 << 20))
    k1 = cache.make_key(a)
    b = tmp_path / "moved.bin"
    b.write_bytes(a.read_bytes())
    assert cache.make_key(b) == k1 and len(k1) == 16
    c = tmp_path / "c.bin"
    c.write_bytes(a.read_bytes() + b"x")
    assert cache.make_key(c) != k1


def test_window_and_url_keys():
    assert cache.window_key("abc", None, None) == "abc"
    assert cache.window_key("abc", 1.0, 2.0) != cache.window_key("abc", 1.0, 3.0)
    assert cache.url_key("Youtube", "x") == cache.url_key("Youtube", "x") != cache.url_key("Youtube", "y")


def test_try_load_requires_complete_marker(tmp_path, monkeypatch):
    from blocks import models
    monkeypatch.setattr(models, "model_sha", lambda n: "sha-" + n)
    d = tmp_path / "idx"
    (d / "thumbs").mkdir(parents=True)
    meta = {"schema": 1, "key": "k", "source": "s", "duration": 10.0, "width": 640, "height": 360, "fps": 30, "has_audio": False,
            "created": 0, "models": {"fast": "sha-fast", "sem": {}}, "params_hash": params.params_hash()}
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "cands.json").write_text(json.dumps([{"i": 0, "t": 0.0, "src": "dense", "thumb": "thumbs/c_000000.jpg"}]))
    (d / "events.json").write_text(json.dumps([{"id": 0, "start": 0, "end": 10, "cands": [0], "reps": [0], "link": -1}]))
    (d / "transcript.json").write_text(json.dumps({"status": "no_audio", "segments": []}))
    np.save(d / "sharp.npy", np.ones(1, np.float32))
    assert cache.try_load(d, "siglip-b16") is None                 # no .complete
    (d / ".complete").write_text("1")
    idx = cache.try_load(d, "siglip-b16")
    assert idx and idx.cached and idx.sem is None and idx.transcript_status == "no_audio" and idx.fast is None
    meta["params_hash"] = "other"
    (d / "meta.json").write_text(json.dumps(meta))
    assert cache.try_load(d, "siglip-b16") is None                 # params changed -> rebuild
    meta["params_hash"] = params.params_hash()
    meta["models"]["fast"] = "different"
    (d / "meta.json").write_text(json.dumps(meta))
    assert cache.try_load(d, "siglip-b16") is None                 # fast model changed -> rebuild


def test_cleanup_removes_stale_tmp_and_old_index(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_SENSE_CACHE", str(tmp_path))
    root = tmp_path / "index"
    old, tmp, fresh = root / "old", root / "k.tmp-1", root / "fresh"
    for d in (old, tmp, fresh):
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")
    ancient = 1_000_000
    os.utime(old / "meta.json", (ancient, ancient))
    os.utime(tmp, (ancient, ancient))
    cache.cleanup({"index_ttl_days": 30, "keep_media_days": 7})
    assert not old.exists() and not tmp.exists() and fresh.exists()
