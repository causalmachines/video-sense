"""Full-resolution frame extraction (§5 Step 15.1)."""
from __future__ import annotations

import secrets
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .budget import tier_size
from .params import TIER_W
from .types import Pick


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)


def frame_name(n: int, t: float) -> str:
    s = int(round(t))
    return f"f{n:02d}_t{s // 60:02d}{s % 60:02d}.jpg" if s < 6000 else f"f{n:02d}_t{s}.jpg"


def extract_one(src: Path, pick: Pick, out: Path, src_w: int, src_h: int) -> bool:
    w = pick.width or TIER_W[pick.tier]
    vf = (f"scale=-2:{w}" if src_h > src_w else f"scale={w}:-2") + ",format=yuv420p"
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{pick.t:.3f}", "-i", str(src),
                            "-frames:v", "1", "-vf", vf, "-q:v", "3", str(out)], capture_output=True)
    except OSError:
        return False
    return r.returncode == 0 and out.exists() and out.stat().st_size > 1024


def extract(src: Path, picks: list[Pick], out_dir: Path, thumb_of, src_w: int, src_h: int) -> list[str]:
    """Fill pick.path. thumb_of(pick) -> thumbnail path used on failure. Returns notes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    jobs = [(n, p) for n, p in enumerate(picks, 1)]

    def work(job):
        n, p = job
        dst = out_dir / frame_name(n, p.t)
        if extract_one(src, p, dst, src_w, src_h):
            p.path = str(dst.resolve())
            return None
        th = thumb_of(p)
        if th and Path(th).exists():
            shutil.copyfile(th, dst)
            p.path, p.tier, p.width = str(dst.resolve()), "S", 0
            return f"frame t={p.t:.1f} from thumbnail"
        return f"frame t={p.t:.1f} could not be extracted"

    with ThreadPoolExecutor(4) as ex:
        notes = [x for x in ex.map(work, jobs) if x]
    return notes
