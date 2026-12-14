"""Candidate extraction: one ffmpeg decode pass (dense + scene) or sparse keyframes (§5 Step 5)."""
from __future__ import annotations

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import params as P
from .types import Cand, VSExit

PRIORITY = {"scene": 0, "key": 1, "dense": 2, "seek": 3}


def _ffmpeg(cmd: list[str], hwaccel: bool) -> subprocess.CompletedProcess:
    """Run ffmpeg; with hwaccel, retry once without it on failure."""
    base = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-nostdin", "-threads", "0"]
    for use_hw in ([True, False] if hwaccel else [False]):
        full = base + (["-hwaccel", "auto"] if use_hw else []) + cmd
        r = subprocess.run(full, capture_output=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return r
    return r


def showinfo_times(stderr: str) -> list[float]:
    return [float(m) for m in re.findall(r"pts_time:\s*(-?[0-9.]+)", stderr)]


def raw_dense_scene(src: Path, out: Path, start: float, length: float | None, hwaccel: bool) -> list[tuple[float, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    fc = (f"[0:v]split=2[a][b];[a]fps={P.DENSE_FPS},scale={P.THUMB_W}:-2,format=yuv420p[o1];"
          f"[b]scale={P.THUMB_W}:-2,select='gt(scene,{P.SCENE_THR})',format=yuv420p,showinfo[o2]")
    cmd = ([] if not start else ["-ss", str(start)]) + ["-i", str(src)] + ([] if length is None else ["-t", str(length)])
    cmd += ["-filter_complex", fc,
            "-map", "[o1]", "-fps_mode", "vfr", "-q:v", "3", str(out / "dense_%06d.jpg"),
            "-map", "[o2]", "-fps_mode", "vfr", "-q:v", "3", str(out / "scene_%06d.jpg")]
    r = _ffmpeg(cmd, hwaccel)
    # ffmpeg exits non-zero when the scene output gets no packets (no cuts); dense frames are still valid.
    if r.returncode != 0 and not list(out.glob("dense_*.jpg")):
        raise VSExit(4, "cannot decode any frame")
    items = []
    for f in sorted(out.glob("dense_*.jpg")):
        i = int(f.stem.split("_")[1])
        items.append((start + (i - 1) / P.DENSE_FPS, "dense", str(f)))
    times = showinfo_times(r.stderr)
    for f, t in zip(sorted(out.glob("scene_*.jpg")), times):
        items.append((start + t, "scene", str(f)))
    return items


def raw_sparse(src: Path, out: Path, duration: float, hwaccel: bool) -> list[tuple[float, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    cmd = ["-skip_frame", "nokey", "-i", str(src), "-vf", f"scale={P.THUMB_W}:-2,format=yuv420p,showinfo",
           "-fps_mode", "vfr", "-q:v", "3", str(out / "key_%06d.jpg")]
    r = _ffmpeg(cmd, hwaccel)
    if r.returncode != 0:
        raise VSExit(4, "cannot decode any frame")
    items = [(t, "key", str(f)) for f, t in zip(sorted(out.glob("key_*.jpg")), showinfo_times(r.stderr))]
    gap = duration / P.MAX_CANDS * 2
    times = sorted(t for t, _, _ in items)
    seeks = []
    for a, b in zip([0.0] + times, times + [duration]):
        n = int((b - a) // gap)
        seeks += [a + (b - a) * (k + 1) / (n + 1) for k in range(n)] if n > 0 and b - a > gap else []

    def grab(t: float):
        f = out / f"seek_{t:010.3f}.jpg"
        rr = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{t:.3f}", "-i", str(src),
                             "-frames:v", "1", "-vf", f"scale={P.THUMB_W}:-2,format=yuv420p", "-q:v", "3", str(f)],
                            capture_output=True)
        return (t, "seek", str(f)) if rr.returncode == 0 and f.exists() else None
    with ThreadPoolExecutor(4) as ex:
        items += [x for x in ex.map(grab, seeks) if x]
    return items


def merge(items: list[tuple[float, str, str]], max_cands: int = P.MAX_CANDS) -> list[tuple[float, str, str]]:
    """Sort by t, drop near-duplicates (keep higher priority), thin to the cap (§5.2 Merge)."""
    items = sorted(items, key=lambda x: x[0])           # stable
    kept: list[tuple[float, str, str]] = []
    for it in items:
        if kept and it[0] - kept[-1][0] < P.DEDUP_S:
            if PRIORITY[it[1]] < PRIORITY[kept[-1][1]]:
                kept[-1] = it
            continue
        kept.append(it)
    if len(kept) <= max_cands:
        return kept
    strong = [x for x in kept if x[1] in ("scene", "key")]
    weak = [x for x in kept if x[1] not in ("scene", "key")]
    if len(strong) >= max_cands:
        return _thin(strong, max_cands)
    keep_weak = set(map(id, _thin(weak, max_cands - len(strong))))
    return [x for x in kept if x[1] in ("scene", "key") or id(x) in keep_weak]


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
    dur = info["duration"] if end is None else end - start
    raw_dir = out_dir / "raw"
    if info["duration"] <= P.SPARSE_MODE_MIN_S:
        items = raw_dense_scene(src, raw_dir, start, None if end is None else dur, hwaccel)
    else:
        items = raw_sparse(src, raw_dir, info["duration"], hwaccel)
        items = [x for x in items if start <= x[0] <= (end if end is not None else 1e12)]
    items = merge(items, max_cands)
    if not items:
        raise VSExit(4, "cannot decode any frame")
    thumbs = out_dir / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    cands, sharp = [], []
    for i, (t, s, f) in enumerate(items):
        dst = thumbs / f"c_{i:06d}.jpg"
        shutil.copyfile(f, dst)
        cands.append(Cand(i=i, t=round(t, 3), thumb=f"thumbs/{dst.name}", src=s))
        sharp.append(sharpness(str(dst)))
    shutil.rmtree(raw_dir, ignore_errors=True)
    return cands, np.asarray(sharp, dtype=np.float32)
