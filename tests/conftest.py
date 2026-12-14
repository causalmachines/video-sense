import shutil
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "skills" / "video-sense" / "scripts"
sys.path.insert(0, str(SCRIPTS))

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slow tests (perf, fixtures)")
