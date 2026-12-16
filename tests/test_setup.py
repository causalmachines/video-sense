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
                      "persona", "ocr_missing"}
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
