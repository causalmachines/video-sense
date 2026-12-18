"""Developer persona: send each frame at the smallest size that still keeps its on-screen text.

OCR reads the frame at full resolution (the reference), then at smaller sizes. The smallest size that
recovers TEXT_KEEP of the reference characters wins. OCR is a proxy for what the reading model can see,
and text that OCR misses at full resolution cannot be protected.
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from .budget import pick_tokens, tokens
from .params import MAX_TOKENS_PER_IMAGE
from .types import Pick

LONG_SIDES = (768, 1024, 1280)     # tried in this order (binary search), then the largest allowed
TEXT_KEEP = 0.95                   # share of reference characters that must survive
LINE_MATCH = 0.9                   # similarity at which a line counts as read


def _ocr_device() -> dict:
    """RapidOCR keyword arguments that put its three models on the GPU when the config says so."""
    from config import get_config

    from .models import preload_cuda
    if get_config()["accelerator"] != "cuda":
        return {}
    import onnxruntime as ort
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return {}
    preload_cuda(ort)
    return {"det_use_cuda": True, "cls_use_cuda": True, "rec_use_cuda": True}


@lru_cache(maxsize=1)
def engine():
    """Return image -> [text lines], or None when OCR is not installed."""
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR(**_ocr_device())
    except Exception:  # noqa: BLE001 - optional dependency, fail open
        return None

    def read(image) -> list[str]:
        result, _ = ocr(np.asarray(image)[:, :, ::-1])
        return [text for _, text, _ in result or []]
    return read


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def text_recall(reference: list[str], found: list[str]) -> float:
    """Character-weighted share of reference lines that can still be read."""
    wanted = [n for n in map(_norm, reference) if len(n) >= 3]
    if not wanted:
        return 1.0
    have = [_norm(s) for s in found]
    blob = "".join(have)

    def read(line):
        return line in blob or any(SequenceMatcher(None, line, h).ratio() >= LINE_MATCH for h in have)
    return sum(len(x) for x in wanted if read(x)) / sum(map(len, wanted))


def scaled(long_side: int, src_w: int, src_h: int) -> tuple[int, int]:
    s = long_side / max(src_w, src_h)
    return max(2, round(src_w * s / 2) * 2), max(2, round(src_h * s / 2) * 2)


def max_long_side(src_w: int, src_h: int) -> int:
    """Largest long side that is within the per-image token cap, never upscaling."""
    side = max(src_w, src_h) // 2 * 2
    while side > 64 and tokens(*scaled(side, src_w, src_h)) > MAX_TOKENS_PER_IMAGE:
        side -= 16
    return side


def smallest_side(image, read) -> tuple[int, float] | None:
    """(long side, recall) for one full-resolution image, or None if it has no readable text."""
    from PIL import Image
    w, h = image.size
    reference = read(image)
    if not any(len(_norm(s)) >= 3 for s in reference):
        return None
    top = max_long_side(w, h)
    sides = [s for s in LONG_SIDES if s < top] + [top]
    cache: dict[int, float] = {}

    def recall(side: int) -> float:
        if side not in cache:
            cache[side] = text_recall(reference, read(image.resize(scaled(side, w, h), Image.BICUBIC)))
        return cache[side]

    lo, hi = 0, len(sides) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if recall(sides[mid]) >= TEXT_KEEP:
            hi = mid
        else:
            lo = mid + 1
    return sides[lo], recall(sides[lo])


def _full_frame(media: Path, t: float, out: Path) -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", f"{t:.3f}", "-i", str(media),
                        "-frames:v", "1", str(out)], capture_output=True)
    return r.returncode == 0 and out.exists()


def _trim(picks: list[Pick], budget: int, w: int, h: int) -> list[Pick]:
    """Drop frames until the sizes fit the budget, keeping the rest spread over time.

    Never drops the first or last. Each round removes the frame that leaves the shortest hole, so a stretch of
    small changes (ticking boxes in a dialog) is thinned but not wiped out; ties go to the smaller change.
    """
    kept = list(picks)
    while len(kept) > 2 and sum(pick_tokens(p, w, h) for p in kept) > budget:
        i = min(range(1, len(kept) - 1), key=lambda i: (kept[i + 1].t - kept[i - 1].t, kept[i].score))
        del kept[i]
    return kept


def fit(media: Path, picks: list[Pick], budget: int, src_w: int, src_h: int) -> tuple[list[Pick], list[str]]:
    """Set p.width (long side) on every pick with text. Returns (picks that fit the budget, notes)."""
    read = engine()
    if read is None:
        return picks, ["text check off (OCR not installed): small text may be unreadable; run setup.py --install --ocr"]
    from PIL import Image
    lost = 0
    with tempfile.TemporaryDirectory(prefix="video-sense-ocr-") as d:
        for n, p in enumerate(picks):
            path = Path(d) / f"{n}.png"
            if not _full_frame(media, p.t, path):
                continue
            with Image.open(path) as im:
                best = smallest_side(im.convert("RGB"), read)
            if best:
                p.width = best[0]
                lost += best[1] < TEXT_KEEP
    notes = []
    if lost:
        notes.append(f"{lost} frame(s) lose some small text even at the largest size; use --zoom or a higher-resolution recording")
    kept = _trim(picks, budget, src_w, src_h)
    if len(kept) < len(picks):
        notes.append(f"dropped {len(picks) - len(kept)} frame(s) to keep text readable within the budget; raise --budget to see them")
    return kept, notes
