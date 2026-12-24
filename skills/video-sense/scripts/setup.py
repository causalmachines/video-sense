#!/usr/bin/env python3
"""video-sense setup (§5 Step 3). --check never touches the network or imports onnxruntime."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import runtime  # noqa: E402
from blocks import personas  # noqa: E402
from config import (CONFIG_DIR, CONFIG_FILE, CACHE_ROOT, PREFERENCES, ConfigError, check_preference, get_config,  # noqa: E402
                    read_env_file, write_settings)

HERE = Path(__file__).resolve().parent
VERSION = "0.1.0"
BINARIES = ["ffmpeg", "ffprobe", "yt-dlp"]


def _manifest() -> dict:
    return json.loads((HERE / "models.json").read_text(encoding="utf-8"))


def _model_dir() -> Path:
    return Path(os.environ.get("VIDEO_SENSE_MODEL_DIR") or read_env_file(CONFIG_FILE).get("VIDEO_SENSE_MODEL_DIR") or CACHE_ROOT / "models").expanduser()


def _default_models(m: dict) -> list[str]:
    return [k for k, v in m.items() if isinstance(v, dict) and v.get("default")]


def _ocr_installed() -> bool:
    return any(runtime.VENV.glob("[Ll]ib/**/site-packages/rapidocr_onnxruntime")) or any(
        runtime.VENV.glob("Lib/site-packages/rapidocr_onnxruntime"))


def _missing_models(names: list[str] | None = None) -> list[str]:
    d, m = _model_dir(), _manifest()
    out = []
    for name in names or _default_models(m):
        for f in m[name]["files"].values():
            mark = d / (f["name"] + ".verified")
            if not ((d / f["name"]).exists() and mark.exists()):
                out.append(name)
                break
    return out


def _runtime_ready() -> bool:
    version = runtime.venv_version()
    return bool(version and runtime.supported(version) and (runtime.VENV / ".ready").exists())


def missing_binaries(required_only: bool = False) -> list[str]:
    need = ["ffmpeg", "ffprobe"] if required_only else BINARIES
    return [b for b in need if not shutil.which(b)]


def detect_accelerator() -> str:
    if not _runtime_ready():
        return "cpu"
    try:
        out = subprocess.run([str(runtime.venv_python()), "-c", "import onnxruntime as o;print(','.join(o.get_available_providers()))"],
                             capture_output=True, encoding="utf-8", timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "cpu"
    return "coreml" if "CoreMLExecutionProvider" in out else "cuda" if "CUDAExecutionProvider" in out else "cpu"


def install_hint(missing: list[str]) -> str:
    if platform.system() == "Darwin":
        return "brew install " + " ".join({"ffprobe": "ffmpeg"}.get(b, b) for b in missing if b != "ffprobe" or "ffmpeg" not in missing)
    if platform.system() == "Linux":
        return "sudo-free option: download static builds, or ask an admin to install: ffmpeg yt-dlp"
    return "install ffmpeg and yt-dlp (WSL2 recommended on Windows)"


def status(persona: str | None = None) -> dict:
    m = _manifest()
    p = personas.get(persona)
    miss = _missing_models(list(p.models))
    mb = sum(f["mb"] for n in miss for f in m[n]["files"].values())
    env = read_env_file(CONFIG_FILE) if CONFIG_FILE.exists() else {}
    return {"can_proceed": not missing_binaries(True), "first_run": env.get("SETUP_COMPLETE", "false").lower() != "true",
            "missing_binaries": missing_binaries(), "runtime_ready": _runtime_ready(), "models_missing": miss,
            "download_mb": mb, "persona": p.name, "ocr_missing": p.ocr and not _ocr_installed() and (runtime.venv_version() or sys.version_info[:2]) < (3, 13),
            "accelerator": env.get("VIDEO_SENSE_ACCELERATOR") or detect_accelerator(),
            "transcript": env.get("VIDEO_SENSE_TRANSCRIPT", "auto"), "config_file": str(CONFIG_FILE), "version": VERSION,
            "preferences": {k: env.get(v, "") for k, v in PREFERENCES.items()}}


def set_preferences(pairs: list[str], seed_only: bool) -> dict:
    """Store name=value preferences. seed_only keeps any value the user already set (used for the install-time answers)."""
    have = read_env_file(CONFIG_FILE) if CONFIG_FILE.exists() else {}
    updates, skipped, bad = {}, [], []
    for pair in pairs:
        name, _, value = pair.partition("=")
        if not value.strip():
            continue                                   # an unanswered install question
        try:
            key, stored = check_preference(name.strip(), value)
        except ConfigError as e:
            bad.append(str(e))
            continue
        if seed_only and have.get(key):
            skipped.append(name.strip())
        else:
            updates[key] = stored
    if updates:
        write_settings(updates)
    return {"saved": {k: v for k, v in updates.items()}, "kept": skipped, "rejected": bad}


def check() -> int:
    """< 1 s, offline: no hashing, no onnxruntime import."""
    if missing_binaries():
        return 1
    if not _runtime_ready():
        return 1
    return 1 if _missing_models(["fast"]) else 0          # every persona needs at least this one


def scaffold_config() -> None:
    if CONFIG_FILE.exists():
        return
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text("# video-sense config. Secrets live only here.\nSETUP_COMPLETE=false\n", encoding="utf-8")
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except OSError:
        pass


def du(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def show_status() -> dict:
    idx = CACHE_ROOT / "index"
    dirs = [d for d in idx.iterdir() if d.is_dir()] if idx.exists() else []
    return {"venv_mb": du(runtime.VENV) >> 20, "models_mb": du(_model_dir()) >> 20, "indexes": len(dirs),
            "index_mb": sum(du(d) for d in dirs) >> 20, "media_mb": du(CACHE_ROOT / "media") >> 20}


def clean(everything: bool) -> None:
    shutil.rmtree(CACHE_ROOT / "index", ignore_errors=True)
    shutil.rmtree(CACHE_ROOT / "media", ignore_errors=True)
    shutil.rmtree(CACHE_ROOT / "out", ignore_errors=True)
    if everything:
        shutil.rmtree(runtime.VENV, ignore_errors=True)
        shutil.rmtree(_model_dir(), ignore_errors=True)
        shutil.rmtree(CONFIG_DIR, ignore_errors=True)


def download_models(names: list[str], from_dir: str | None = None) -> None:
    py = runtime.venv_python()
    code = ("import sys;sys.path.insert(0,sys.argv[1]);from blocks import models;"
            "src=sys.argv[2];[(models.import_dir(n,src) if src else models.fetch(n)) for n in sys.argv[3:]]")
    r = subprocess.run([str(py if py.exists() else sys.executable), "-c", code, str(HERE), from_dir or "", *names])
    if r.returncode != 0:
        raise SystemExit("model download failed")


def install(gpu: bool, transcript: str | None, models_from: str | None = None, ocr: bool = False,
            persona: str | None = None) -> None:
    p = personas.get(persona)
    miss = missing_binaries(True)
    if miss and platform.system() == "Darwin" and shutil.which("brew"):
        subprocess.run(["brew", "install", "ffmpeg", "yt-dlp"])
    elif missing_binaries():
        print(f"[video-sense] missing: {', '.join(missing_binaries())}. {install_hint(missing_binaries())}", file=sys.stderr)
    scaffold_config()
    runtime.install(gpu, ocr or p.ocr)
    download_models(list(p.models), models_from)
    updates = {"SETUP_COMPLETE": "true", "VIDEO_SENSE_ACCELERATOR": detect_accelerator()}
    if transcript:
        updates["VIDEO_SENSE_TRANSCRIPT"] = transcript
    write_settings(updates)
    try:
        os.chmod(CONFIG_FILE, 0o600)
    except OSError:
        pass


def accept_license(name: str) -> None:
    m = _manifest()
    if name not in m or not m[name].get("requires_acceptance"):
        raise SystemExit(f"{name} does not require license acceptance")
    print(f"{name}: {m[name]['license']}. By accepting you agree to use it for research purposes only.", file=sys.stderr)
    scaffold_config()
    write_settings({"VIDEO_SENSE_ACCEPTED_" + name.upper().replace("-", "_"): "true"})


def main(argv=None) -> int:
    runtime.configure_stdio()
    p = argparse.ArgumentParser(description="video-sense setup")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--json", action="store_true")
    g.add_argument("--install", action="store_true")
    g.add_argument("--models", action="store_true")
    g.add_argument("--accept-license", metavar="NAME")
    g.add_argument("--status", action="store_true")
    g.add_argument("--clean", action="store_true")
    g.add_argument("--set", nargs="+", metavar="NAME=VALUE", help="save preferences: " + ", ".join(sorted(PREFERENCES)))
    g.add_argument("--seed-preferences", nargs="+", metavar="NAME=VALUE", help="save preferences the user has not set yet")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--persona", choices=sorted(personas.PERSONAS), help="install or check what this persona needs (default: generic)")
    p.add_argument("--ocr", action="store_true", help="with --install: add OCR for the developer persona's text check")
    p.add_argument("--transcript", choices=["auto", "off"])
    p.add_argument("--model")
    p.add_argument("--models-from", metavar="DIR", help="install models from a local directory instead of downloading")
    p.add_argument("--all", action="store_true")
    a = p.parse_args(argv)
    if a.check:
        return check()
    if a.install:
        install(a.gpu, a.transcript, a.models_from, a.ocr, a.persona)
        return 0
    if a.models:
        download_models([a.model] if a.model else _default_models(_manifest()), a.models_from)
        return 0
    if a.accept_license:
        accept_license(a.accept_license)
        return 0
    if a.status:
        print(json.dumps(show_status(), indent=1))
        return 0
    if a.clean:
        clean(a.all)
        return 0
    if a.set or a.seed_preferences:
        result = set_preferences(a.set or a.seed_preferences, seed_only=bool(a.seed_preferences))
        print(json.dumps(result))
        return 1 if result["rejected"] and not result["saved"] else 0
    print(json.dumps(status(a.persona)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
