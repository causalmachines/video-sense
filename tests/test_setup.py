import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import SCRIPTS


def run_setup(*args, home):
    env = {**os.environ, "HOME": str(home), "USERPROFILE": str(home)}
    return subprocess.run([sys.executable, str(SCRIPTS / "setup.py"), *args], capture_output=True, text=True, env=env)


def test_json_status_shape(tmp_path):
    t = time.time()
    r = run_setup("--json", home=tmp_path)
    assert time.time() - t < 5
    d = json.loads(r.stdout)
    assert set(d) == {"can_proceed", "first_run", "missing_binaries", "runtime_ready", "models_missing", "download_mb",
                      "accelerator", "transcript", "config_file", "version",
                      "persona", "ocr_missing", "preferences"}
    assert d["first_run"] is True and d["runtime_ready"] is False and "fast" in d["models_missing"]
    assert d["download_mb"] > 0 and d["version"] == "0.1.0"


def test_check_fails_when_not_ready_and_is_fast(tmp_path):
    t = time.time()
    assert run_setup("--check", home=tmp_path).returncode == 1
    assert time.time() - t < 3


def test_accept_license_and_config_mode(tmp_path):
    r = run_setup("--accept-license", "mobileclip2-s2", home=tmp_path)
    assert r.returncode == 0
    cfg = tmp_path / ".config" / "video-sense" / ".env"
    assert "VIDEO_SENSE_ACCEPTED_MOBILECLIP2_S2" in cfg.read_text()
    if os.name != "nt":
        assert oct(cfg.stat().st_mode & 0o777) == "0o600"
    before = cfg.read_text()
    run_setup("--json", home=tmp_path)
    assert cfg.read_text() == before                      # never overwritten by scaffold
    assert run_setup("--accept-license", "siglip-b16", home=tmp_path).returncode != 0


def test_hook_always_exit_zero(tmp_path):
    hook = Path(__file__).resolve().parent.parent / "hooks" / "scripts" / "check-setup.sh"
    import shutil
    bash = shutil.which("bash")   # full path: the second run strips PATH, which would hide bash itself
    if not bash:
        pytest.skip("no bash")
    r = subprocess.run([bash, str(hook)], capture_output=True, text=True, env={**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)})
    assert r.returncode == 0 and len(r.stdout.strip().splitlines()) <= 1
    r = subprocess.run([bash, str(hook)], capture_output=True, text=True, env={"PATH": "/nonexistent", "HOME": str(tmp_path)})
    assert r.returncode == 0


def test_gpu_only_for_long_videos_or_ocr(monkeypatch):
    import config
    monkeypatch.setenv("VIDEO_SENSE_ACCELERATOR", "cuda")
    monkeypatch.delenv("VIDEO_SENSE_GPU_MIN_SECONDS", raising=False)
    try:
        assert config.choose_accelerator(120, False) == "cpu"
        assert config.get_config()["accelerator"] == "cpu"
        assert config.choose_accelerator(120, True) == "cuda"
        assert config.choose_accelerator(600, False) == "cuda"
        monkeypatch.setenv("VIDEO_SENSE_GPU_MIN_SECONDS", "0")
        assert config.choose_accelerator(5, False) == "cuda"
        monkeypatch.setenv("VIDEO_SENSE_ACCELERATOR", "cpu")
        assert config.choose_accelerator(600, True) == "cpu"
    finally:
        config._chosen = None


def test_old_audio_settings_mean_captions_only(monkeypatch):
    import config
    for old in ("groq", "openai", "whisperx"):
        monkeypatch.setenv("VIDEO_SENSE_TRANSCRIPT", old)
        assert config.get_config()["transcript"] == "auto"
    monkeypatch.setenv("VIDEO_SENSE_TRANSCRIPT", "bogus")
    with pytest.raises(config.ConfigError):
        config.get_config()


def test_installed_packages_are_pinned_exactly():
    import re

    import runtime
    for req in runtime.req_list(gpu=True, ocr=True) + runtime.req_list():
        assert re.match(r"^[A-Za-z0-9_.-]+(\[[a-z,]+\])?==[0-9][0-9.]*(;.*)?$", req), req


def test_preferences_are_validated_seeded_and_changed(tmp_path):
    def prefs(*args):
        r = run_setup(*args, home=tmp_path)
        return r.returncode, json.loads(r.stdout)
    rc, d = prefs("--seed-preferences", "budget=medium", "gpu=never", "keep_media_days=")
    assert rc == 0 and d["saved"] == {"VIDEO_SENSE_BUDGET": "medium", "VIDEO_SENSE_GPU": "never"}      # the empty answer is skipped
    rc, d = prefs("--seed-preferences", "budget=large")
    assert d["kept"] == ["budget"] and d["saved"] == {}                                                 # seeding never overwrites
    rc, d = prefs("--set", "budget=large", "keep_media_days=3")
    assert d["saved"] == {"VIDEO_SENSE_BUDGET": "large", "VIDEO_SENSE_KEEP_MEDIA_DAYS": "3"}
    rc, d = prefs("--set", "gpu=sometimes")
    assert rc == 1 and d["rejected"] and not d["saved"]
    assert prefs("--set", "color=red")[0] == 1
    rc, d = prefs("--set", "persona=Student")
    assert rc == 0 and d["saved"] == {"VIDEO_SENSE_PERSONA": "student"}
    rc, d = prefs("--set", "persona=wizard")
    assert rc == 1 and d["rejected"] and not d["saved"]
    status = json.loads(run_setup("--json", home=tmp_path).stdout)
    assert status["preferences"] == {"budget": "large", "gpu": "never", "keep_media_days": "3", "persona": "student"}


def test_named_budgets_and_gpu_never(monkeypatch):
    import config
    monkeypatch.delenv("VIDEO_SENSE_BUDGET", raising=False)
    for name, tokens in (("small", 3000), ("medium", 6000), ("large", 12000), ("4500", 4500)):
        monkeypatch.setenv("VIDEO_SENSE_BUDGET", name)
        assert config.get_config()["budget"] == tokens
    monkeypatch.setenv("VIDEO_SENSE_ACCELERATOR", "cuda")
    monkeypatch.setenv("VIDEO_SENSE_GPU", "never")
    assert config.get_config()["accelerator"] == "cpu"
    monkeypatch.setenv("VIDEO_SENSE_GPU", "always")
    with pytest.raises(config.ConfigError):
        config.get_config()
