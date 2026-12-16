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


def sample_frames(src: Path, out: Path, start: float, length: float | None, hwaccel: bool,
                  fps: float = P.DENSE_FPS, thumb_w: int = P.THUMB_W) -> list[tuple[float, str]]:
    """Thumbnails at fps as (time, path), in time order."""
    out.mkdir(parents=True, exist_ok=True)
    cmd = ([] if not start else ["-ss", str(start)]) + ["-i", str(src)] + ([] if length is None else ["-t", str(length)])
    cmd += ["-vf", f"fps={fps},scale={thumb_w}:-2,format=yuv420p", "-q:v", "3", str(out / "dense_%06d.jpg")]
    r = _ffmpeg(cmd, hwaccel)
    files = sorted(out.glob("dense_*.jpg"))
    if r.returncode != 0 and not files:
        raise VSExit(4, "cannot decode any frame")
    return [(start + (int(f.stem.split("_")[1]) - 1) / fps, str(f)) for f in files]


def patch_means(path: str, patch_px: int = P.PATCH_PX) -> np.ndarray:
    """Mean RGB of each patch_px x patch_px patch (edge patches may be smaller)."""
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB").reduce(patch_px), dtype=np.float32)


def drop_redundant(frames: list[tuple[float, str]], thr: float = P.PATCH_DIFF_THR,
                   patch_px: int = P.PATCH_PX) -> list[tuple[float, str]]:
    """Keep a frame only if some patch mean differs from the last *kept* frame by more than thr (0-255).

    Comparing with the last kept frame, not the previous one, means a slow fade still adds up to a new frame.
    """
    kept: list[tuple[float, str]] = []
    last = None
    for t, path in frames:
        means = patch_means(path, patch_px)
        if last is None or float(np.abs(means - last).max()) > thr:
            kept.append((t, path))
            last = means
    return kept


def sharpest_per_second(frames: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """Keep the least blurred frame of each second (handheld and head-mounted cameras)."""
    best: dict[int, tuple[float, tuple[float, str]]] = {}
    for frame in frames:
        score, second = sharpness(frame[1]), int(frame[0])
        if second not in best or score > best[second][0]:
            best[second] = (score, frame)
    return [best[k][1] for k in sorted(best)]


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
                     hwaccel: bool = False, max_cands: int = P.MAX_CANDS, persona=None) -> tuple[list[Cand], np.ndarray]:
    """Return candidates (thumbs moved into out_dir/thumbs) and sharpness array."""
    import shutil
    raw_dir = out_dir / "raw"
    fps = persona.fps if persona else P.DENSE_FPS
    thumb_w = persona.thumb_w if persona else P.THUMB_W
    frames = sample_frames(src, raw_dir, start, None if end is None else end - start, hwaccel, fps, thumb_w)
    if persona and persona.sharpest_per_s:
        frames = sharpest_per_second(frames)
    if persona:
        kept = drop_redundant(frames, persona.diff_thr, persona.patch_px)
        max_cands = max(max_cands, persona.max_cands)
    else:
        kept = drop_redundant(frames)
    items = _thin(kept, max_cands)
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
