"""Event segmentation, representatives and returning scenes (Â§5 Step 7)."""
from __future__ import annotations

import numpy as np

from .params import (DENSE_FPS, FALLBACK_EVENT_S, RETURN_COS, REPS_MID_S, REPS_PER_EVENT, REPS_SHORT_S, SEG_HARD_D, SEG_K_MAD,
                     SEG_MAX_LEN_S, SEG_MIN_D, SEG_MIN_LEN_S, SEG_WIN)
from .types import Cand, Event


def boundaries(E: np.ndarray, t: np.ndarray) -> list[int]:
    """Start indices of events. E: (N,D) L2-normalised, t: (N,) sorted seconds."""
    if len(t) < 3:
        return [0]
    raw = 1.0 - (E[1:] * E[:-1]).sum(1)                       # change between neighbours
    d = np.convolve(raw, np.ones(SEG_WIN) / SEG_WIN, "same")   # smooth camera jitter
    med = np.median(d)
    thr = max(med + SEG_K_MAD * 1.4826 * np.median(np.abs(d - med)), SEG_MIN_D)
    flagged = np.flatnonzero(d > thr)
    # collapse each run of flagged steps to the raw-difference peak inside it (±1 for the smoothing spread)
    peaks, run = [], []
    for j in list(flagged) + [None]:
        if run and (j is None or j != run[-1] + 1):
            lo, hi = max(0, run[0] - SEG_WIN // 2), min(len(raw) - 1, run[-1] + SEG_WIN // 2)
            peaks.append(lo + int(np.argmax(raw[lo:hi + 1])))
            run = []
        if j is not None:
            run.append(int(j))
    # An obvious cut always counts: in a short clip a few big changes can raise the adaptive threshold above themselves.
    peaks = sorted(set(peaks) | set(np.flatnonzero(raw > SEG_HARD_D).tolist()))
    cuts, last = [0], t[0]
    for i in (np.array(peaks, dtype=int) + 1):
        if t[i] - last >= SEG_MIN_LEN_S:
            cuts.append(int(i))
            last = t[i]
    return cuts


def _cuts_on_grid(E: np.ndarray, t: np.ndarray, duration: float, fps: float) -> list[int]:
    """Run boundaries() on a regular time grid where each instant holds the last kept frame.

    Redundant frames are dropped before this point. Without the grid, neighbours would always differ, which
    would inflate the median-based change threshold and hide real boundaries.
    """
    grid = np.arange(t[0], duration, 1.0 / fps)
    if len(grid) == 0:
        return [0]
    held = np.searchsorted(t, grid + 1e-3, "right") - 1
    return sorted({0} | {int(held[g]) for g in boundaries(E[held], grid)})


def _split_long(cuts: list[int], t: np.ndarray, duration: float) -> list[int]:
    out = []
    bounds = cuts + [len(t)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        out.append(a)
        end = t[b] if b < len(t) else duration
        span = end - t[a]
        if span > SEG_MAX_LEN_S:
            parts = int(np.ceil(span / SEG_MAX_LEN_S))
            for k in range(1, parts):
                tt = t[a] + span * k / parts
                j = int(np.searchsorted(t, tt))
                if a < j < b and j not in out:
                    out.append(j)
    return sorted(set(out))


def n_reps(length_s: float) -> int:
    return 1 if length_s < REPS_SHORT_S else 2 if length_s < REPS_MID_S else REPS_PER_EVENT


def _pick_reps(idx: list[int], E: np.ndarray | None, sharp: np.ndarray, n: int, t: np.ndarray) -> list[int]:
    n = min(n, len(idx))
    if E is None:
        if n == 1 or len(idx) < 3:
            return [idx[len(idx) // 2]]
        return sorted({idx[0], idx[len(idx) // 2], idx[-1]})[:max(n, 3)]
    first = max(idx, key=lambda i: (sharp[i], -t[i]))
    chosen = [first]
    while len(chosen) < n:
        dist = {i: min(1.0 - float(E[i] @ E[j]) for j in chosen) for i in idx if i not in chosen}
        chosen.append(max(dist, key=lambda i: (dist[i], -t[i])))
    return sorted(chosen)


def segment(cands: list[Cand], E: np.ndarray | None, sharp: np.ndarray, duration: float,
            fps: float = DENSE_FPS) -> list[Event]:
    t = np.array([c.t for c in cands], dtype=np.float64)
    if E is None:
        cuts = [0]
        for i in range(1, len(t)):
            if int((t[i] - t[0]) // FALLBACK_EVENT_S) != int((t[i - 1] - t[0]) // FALLBACK_EVENT_S):
                cuts.append(i)
    else:
        cuts = _cuts_on_grid(E, t, duration, fps)
    cuts = _split_long(cuts, t, duration)
    events: list[Event] = []
    bounds = cuts + [len(t)]
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        idx = list(range(a, b))
        start = float(t[a])
        end = float(t[b]) if b < len(t) else float(duration)
        reps = _pick_reps(idx, E, sharp, n_reps(end - start), t)
        events.append(Event(id=k, start=start, end=end, cands=idx, reps=reps))
        for i in idx:
            cands[i].event = k
    if E is not None:
        means = np.stack([_unit(E[e.cands].mean(0)) for e in events])
        for j, e in enumerate(events):
            if j >= 2:
                sims = means[:j - 1] @ means[j]
                i = int(np.argmax(sims))
                if sims[i] > RETURN_COS:
                    e.link = i
    return events


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def mean_fast(events: list[Event], E: np.ndarray | None) -> np.ndarray | None:
    if E is None:
        return None
    return np.stack([_unit(E[e.cands].astype(np.float32).mean(0)) for e in events])
