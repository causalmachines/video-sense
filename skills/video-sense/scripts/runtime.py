"""Process helpers (derived from claude-video, MIT) plus the video-sense venv bootstrap."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

VENV = Path.home() / ".cache/video-sense/venv"
REQS = ["numpy>=1.26,<3", "onnxruntime>=1.18,<2", "tokenizers>=0.19,<1", "Pillow>=10,<12"]


def configure_stdio() -> None:
    """Call at script entry only, leaving imported modules' streams untouched."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if reconfigure is not None:
            try:
                reconfigure(encoding='utf-8', errors='backslashreplace')
            except (OSError, ValueError):
                pass


def log(msg: str) -> None:
    print(f"[video-sense] {msg}", file=sys.stderr)


def diagnostic(value, limit: int = 3000) -> str:
    if isinstance(value, bytes):
        value = value.decode('utf-8', errors='replace')
    return str(value or '').strip()[-limit:]


def run_text(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Capture diagnostics predictably, including Windows pipes and launch failures."""
    try:
        return subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', **kwargs)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f'{cmd[0]} timed out: {diagnostic(exc.stderr)}') from None
    except OSError as exc:
        raise SystemExit(
            f'Cannot run {cmd[0]} ({type(exc).__name__}). Check that the executable is installed '
            'and permitted by your operating system, then retry.'
        ) from None


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(map(str, cmd[:3]))}")


# --- venv bootstrap (spec §3.1) ------------------------------------------------

def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def platform_fingerprint() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}|{platform.machine()}|{platform.system()}"


def _ready() -> bool:
    marker = VENV / ".ready"
    if not (venv_python().exists() and marker.exists()):
        return False
    try:
        # the fingerprint is recorded at install time; invalidate if the host changed
        if marker.read_text().strip().split("|", 1)[1:] != platform_fingerprint().split("|", 1)[1:]:
            marker.unlink(missing_ok=True)
            return False
    except (OSError, IndexError):
        return False
    return True


def ensure(reexec: bool = True) -> bool:
    """Return True if running inside a ready venv. Re-exec into it when it exists."""
    try:
        if Path(sys.prefix).resolve() == VENV.resolve():
            return True
    except OSError:
        pass
    if _ready():
        if reexec:
            argv = [str(venv_python()), *sys.argv]
            if os.name == "nt":      # os.execv on Windows re-joins argv without quoting, splitting arguments with spaces
                sys.exit(subprocess.run(argv).returncode)
            os.execv(argv[0], argv)
        return True
    return False  # caller uses the stdlib fallback (§5.9)


OCR_REQ = "rapidocr-onnxruntime>=1.3,<2"      # optional: text check for the developer persona


def req_list(gpu: bool = False, ocr: bool = False) -> list[str]:
    return ([OCR_REQ] if ocr else []) + [("onnxruntime-gpu" + r[len("onnxruntime"):]) if gpu and r.startswith("onnxruntime") else r for r in REQS]


def install(gpu: bool = False, ocr: bool = False) -> None:
    uv = shutil.which("uv")
    py = venv_python()
    if uv:
        if not py.exists():                     # recreating would drop packages another persona added
            run([uv, "venv", "--python", "3.11", str(VENV)])
        run([uv, "pip", "install", "--python", str(py), *req_list(gpu, ocr)])
    else:
        if not py.exists():
            run([sys.executable, "-m", "venv", str(VENV)])
        run([str(py), "-m", "pip", "install", "-q", *req_list(gpu, ocr)])
    (VENV / ".ready").write_text(platform_fingerprint())
