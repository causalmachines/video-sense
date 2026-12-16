"""Candidate extraction: sample at DENSE_FPS, then drop redundant frames (§5 Step 5)."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import params as P
from .types import Cand, VSExit


def _ffmpeg(cmd: list[str], hwaccel: bool) -> subprocess.CompletedProcess:
    """Run ffmpeg; with hwaccel, retry once without it on failure."""
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "0"]
    for use_hw in ([True, False] if hwaccel else [False]):
        full = base + (["-hwaccel", "auto"] if use_hw else []) + cmd
        r = subprocess.run(full, capture_output=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return r
    return r


def sample_frames(src: Path, out: Path, start: float, length: float | None, hwaccel: bool) -> list[tuple[float, str]]:
    """Thumbnails at DENSE_FPS as (time, path), in time order."""
    out.mkdir(parents=True, exist_ok=True)
    cmd = ([] if not start else ["-ss", str(start)]) + ["-i", str(src)] + ([] if length is None else ["-t", str(length)])
    cmd += ["-vf", f"fps={P.DENSE_FPS},scale={P.THUMB_W}:-2,format=yuv420p", "-q:v", "3", str(out / "dense_%06d.jpg")]
    r = _ffmpeg(cmd, hwaccel)
    files = sorted(out.glob("dense_*.jpg"))
    if r.returncode != 0 and not files:
        raise VSExit(4, "cannot decode any frame")
    return [(start + (int(f.stem.split("_")[1]) - 1) / P.DENSE_FPS, str(f)) for f in files]


def patch_means(path: str) -> np.ndarray:
    """Mean RGB of each PATCH_PX x PATCH_PX patch (edge patches may be smaller)."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB").reduce(P.PATCH_PX), dtype=np.float32)


def drop_redundant(frames: list[tuple[float, str]], thr: float = P.PATCH_DIFF_THR) -> list[tuple[float, str]]:
    """Keep a frame only if some patch mean differs from the last *kept* frame by more than thr (0-255).

    Comparing with the last kept frame, not the previous one, means a slow fade still adds up to a new frame.
    """
    kept: list[tuple[float, str]] = []
    last = None
    for t, path in frames:
        means = patch_means(path)
        if last is None or float(np.abs(means - last).max()) > thr:
            kept.append((t, path))
            last = means
    return kept


def _thin(items, n):
    if n <= 0:
        return []
    if len(items) <= n:
        return list(items)
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def sharpness(path: str) -> float:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return 0.0
    lap = (-4 * a[1:-1, 1:-1] + a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return float(lap.var())


def build_candidates(src: Path, out_dir: Path, info: dict, start: float = 0.0, end: float | None = None,
                     hwaccel: bool = False, max_cands: int = P.MAX_CANDS) -> tuple[list[Cand], np.ndarray]:
    """Return candidates (thumbs moved into out_dir/thumbs) and sharpness array."""
    import shutil
    raw_dir = out_dir / "raw"
    frames = sample_frames(src, raw_dir, start, None if end is None else end - start, hwaccel)
    items = _thin(drop_redundant(frames), max_cands)
    if not items:
        raise VSExit(4, "cannot decode any frame")
    thumbs = out_dir / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    cands, sharp = [], []
    for i, (t, f) in enumerate(items):
        dst = thumbs / f"c_{i:06d}.jpg"
        shutil.copyfile(f, dst)
        cands.append(Cand(i=i, t=round(t, 3), thumb=f"thumbs/{dst.name}", src="dense"))
        sharp.append(sharpness(str(dst)))
    shutil.rmtree(raw_dir, ignore_errors=True)
    return cands, np.asarray(sharp, dtype=np.float32)
