"""Process helpers (derived from claude-video, MIT) plus the video-sense venv bootstrap."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

VENV = Path.home() / ".cache/video-sense/venv"
# Exact versions are installed; the range each one is known to work in is listed in the README.
# The venv is built on the user's own Python. Where one release does not cover every version, pip picks by marker.
REQS = ["numpy==2.2.6; python_version < '3.12'", "numpy==2.5.5; python_version >= '3.12'",
        "onnxruntime==1.23.2; python_version < '3.14'", "onnxruntime==1.24.4; python_version >= '3.14'",
        "tokenizers==0.23.3", "Pillow==11.3.0"]
MIN_PY, MAX_PY = (3, 10), (3, 14)
UV_PY = "3.12"                                 # what uv fetches when the user's Python is outside that range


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


def supported(version: tuple[int, int]) -> bool:
    """Whether every pinned package has a build for this Python on this machine."""
    top = MAX_PY
    if platform.system() == "Darwin" and platform.machine() == "x86_64":
        top = (3, 13)                          # onnxruntime stopped shipping Intel Mac builds before 3.14
    return MIN_PY <= version <= top


def venv_version() -> tuple[int, int] | None:
    """The venv's Python version, or None if it is missing or its base Python was removed or upgraded."""
    try:
        cfg = dict(map(str.strip, ln.split("=", 1))
                   for ln in (VENV / "pyvenv.cfg").read_text(encoding="utf-8").splitlines() if "=" in ln)
        major, minor = (cfg.get("version") or cfg["version_info"]).split(".")[:2]
        version = (int(major), int(minor))
        if not (venv_python().exists() and Path(cfg["home"]).exists()):
            return None
        # on Linux and macOS a system upgrade can repoint the venv's python at a newer release
        real = re.fullmatch(r"python(\d+)\.(\d+)", Path(os.path.realpath(venv_python())).name)
        if real and (int(real[1]), int(real[2])) != version:
            return None
    except (OSError, KeyError, ValueError):
        return None
    return version


def _ready() -> bool:
    marker = VENV / ".ready"
    version = venv_version()
    if not (version and supported(version) and marker.exists()):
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


# optional: text check for the developer persona; it has no release for Python 3.13 and later
OCR_REQ = "rapidocr-onnxruntime==1.4.4; python_version < '3.13'"


def _gpu_req(req: str) -> str:
    """The CUDA 12 build of the same onnxruntime release, with the CUDA libraries from pip."""
    return req.replace("onnxruntime==", "onnxruntime-gpu[cuda,cudnn]==")


def req_list(gpu: bool = False, ocr: bool = False) -> list[str]:
    return ([OCR_REQ] if ocr else []) + [_gpu_req(r) if gpu else r for r in REQS]


def has_gpu_runtime() -> bool:
    return any(VENV.glob("[Ll]ib/**/onnxruntime_gpu-*"))


def install(gpu: bool = False, ocr: bool = False) -> None:
    uv = shutil.which("uv")
    py = venv_python()
    gpu = gpu or has_gpu_runtime()              # installing the CPU package on top would break the GPU one
    version = venv_version()
    if version and not supported(version):
        version = None
    if not version:                             # a usable venv is kept: recreating drops packages a persona added
        own = sys.version_info[:2]
        if not (supported(own) or uv):
            raise SystemExit(f"video-sense needs Python {MIN_PY[0]}.{MIN_PY[1]} to {MAX_PY[0]}.{MAX_PY[1]} "
                             f"(3.13 at most on Intel Macs); this is {own[0]}.{own[1]}. "
                             "Run setup with a supported Python, or install uv.")
        if VENV.exists():
            log("rebuilding the venv: its Python is missing, changed or unsupported")
            ocr = ocr or any(VENV.glob("[Ll]ib/**/rapidocr_onnxruntime"))
            shutil.rmtree(VENV)
        version = own if supported(own) else tuple(map(int, UV_PY.split(".")))
        base = sys.executable if supported(own) else UV_PY
        run([uv, "venv", "--python", base, str(VENV)] if uv else [sys.executable, "-m", "venv", str(VENV)])
    log(f"installing for Python {version[0]}.{version[1]}")
    if ocr and version >= (3, 13):
        log("OCR is not available for Python 3.13 and later: the developer persona runs without its text check")
        ocr = False
    pip = [uv, "pip"] if uv else [str(py), "-m", "pip"]
    where = ["--python", str(py)] if uv else []
    run([*pip, "install", *where, *([] if uv else ["-q"]), *req_list(gpu, ocr)])
    if gpu:
        # OCR depends on the CPU package, which shares files with the GPU one: remove it and restore the GPU files
        yes = [] if uv else ["-y"]
        again = "--reinstall" if uv else "--force-reinstall"
        run([*pip, "uninstall", *where, *yes, "onnxruntime"])
        gpu_only = [_gpu_req(r).replace("[cuda,cudnn]", "") for r in REQS if r.startswith("onnxruntime")]
        run([*pip, "install", *where, again, "--no-deps", *gpu_only])
    (VENV / ".ready").write_text(platform_fingerprint())
