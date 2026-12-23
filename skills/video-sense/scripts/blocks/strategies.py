"""Frame selection per intent (§5 Step 13). Each strategy returns Picks; packing decides the final set."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .params import (COVER_RESERVE, FILL_GAP_S, FILL_MAX, MERGE_GAP_S, MMR_LAMBDA, PEAK_TIE, PICK_DEDUP_S, RECENCY_W,
                     Z_CONF_HIGH, Z_CONF_LOW, Z_COUNT, ZOOM_HALF_S, ZOOM_N)
from .relevance import Rel, confidence_of, r_hat, robust_z
from .types import Event, Pick, Plan, mmss

LOW_CONF_INTENTS = {"locate", "detail", "attribute", "order", "cause", "last_seen"}
RESERVE_INTENTS = {"locate", "detail", "attribute", "order", "cause", "last_seen"}
FILL_INTENTS = RESERVE_INTENTS | {"summary", "steps"}   # the others are deliberately narrow


@dataclass
class Ctx:
    events: list[Event]
    cands: list                  # list[Cand]
    sharp: np.ndarray
    duration: float
    mean_fast: np.ndarray | None
    rel: Rel
    plan: Plan
    k_hint: int
    transcript: list[dict] = field(default_factory=list)
    seg_scores: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.rhat = r_hat(self.events)

    def event_at(self, t: float) -> int:
        for e in self.events:
            if e.start <= t < e.end:
                return e.id
        return self.events[-1].id if self.events and t >= self.events[-1].start else 0


# --- helpers ---------------------------------------------------------------------------

def event_sim(c: Ctx, a: Event, b: Event) -> float:
    if a.link == b.id or b.link == a.id:
        return 1.0
    if c.mean_fast is None:
        return 0.0
    return max(0.0, float(c.mean_fast[a.id] @ c.mean_fast[b.id]))


def mmr(c: Ctx, events: list[Event], n: int, lam: float = MMR_LAMBDA, chosen: tuple = ()) -> list[Event]:
    S = list(chosen)
    pool = [e for e in events if e not in S]
    while pool and len(S) < len(chosen) + n:
        best = max(pool, key=lambda e: (lam * c.rhat[e.id] - (1 - lam) * max((event_sim(c, e, s) for s in S), default=0.0), -e.start))
        S.append(best)
        pool.remove(best)
    return S[len(chosen):]


def coverage(c: Ctx, events: list[Event], n: int, exclude=()) -> list[Event]:
    """k-center over [mean_fast, 0.5*t/duration]; first pick = longest event; chronological output."""
    pool = [e for e in events if e not in exclude]
    n = min(n, len(pool))
    if n <= 0:
        return []
    feats = []
    for e in pool:
        tpos = np.array([0.5 * ((e.start + e.end) / 2) / max(c.duration, 1e-6)], np.float32)
        f = c.mean_fast[e.id] if c.mean_fast is not None else np.zeros(0, np.float32)
        feats.append(np.concatenate([f, tpos]))
    F = np.stack(feats)
    first = max(range(len(pool)), key=lambda i: (pool[i].end - pool[i].start, -pool[i].start))
    chosen = [first]
    d = np.linalg.norm(F - F[first], axis=1)
    while len(chosen) < n:
        d_masked = d.copy()
        d_masked[chosen] = -1
        nxt = int(np.argmax(d_masked))          # argmax picks the first (lowest t, pool is sorted) on ties
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(F - F[nxt], axis=1))
    return sorted((pool[i] for i in chosen), key=lambda e: e.start)


def best_frame(c: Ctx, e: Event, prefer: str = "rel") -> int:
    """Candidate index within e: max probe cosine among reps (rel) or max sharpness."""
    if prefer == "rel" and c.rel.rep_sim:
        scored = [(c.rel.rep_sim[i], -c.cands[i].t, i) for i in e.reps if i in c.rel.rep_sim]
        if scored:
            return max(scored)[2]
    return max(e.cands, key=lambda i: (c.sharp[i], -c.cands[i].t))


def frames_around(t: float, half: float, n: int, duration: float) -> list[float]:
    a, b = max(0.0, t - half), min(duration, t + half)
    if n <= 1 or b <= a:
        return [round(min(max(t, 0.0), duration), 3)]
    return [round(a + (b - a) * k / (n - 1), 3) for k in range(n)]


def neighbour(c: Ctx, e: Event, ref: int, lo: float = 1.0, hi: float = 2.0) -> int | None:
    t0 = c.cands[ref].t
    pool = [i for i in e.cands if i != ref]
    if not pool:
        return None
    near = [i for i in pool if lo <= abs(c.cands[i].t - t0) <= hi]
    cand = near or pool
    return min(cand, key=lambda i: (abs(abs(c.cands[i].t - t0) - lo), c.cands[i].t))


def _pick(c: Ctx, i: int, e: Event, tier: str, role: str, why: str, score: float | None = None) -> Pick:
    return Pick(t=c.cands[i].t, event=e.id, tier=tier, role=role, why=why[:60], score=float(e.z if score is None else score))


def _span(e: Event) -> str:
    return f"{mmss(e.start)}–{mmss(e.end)}"


def _probe_label(c: Ctx) -> str:
    return c.plan.probes[0] if c.plan.probes else "question"


def _reserve(c: Ctx, chosen: list[Event], frac: float = COVER_RESERVE) -> list[Pick]:
    n = math.ceil(frac * c.k_hint)
    out = []
    for e in coverage(c, c.events, n, exclude=chosen):
        i = best_frame(c, e, "sharp")
        out.append(_pick(c, i, e, "S", "coverage", f"coverage of {_span(e)}", score=0.0))
    return out


def _ranked(c: Ctx) -> list[Event]:
    return sorted(c.events, key=lambda e: (-e.z, e.start))


def _window_events(c: Ctx, a: float, b: float, exclude=()) -> list[Event]:
    return [e for e in c.events if e.end > a and e.start < b and e not in exclude]


def window_for(e: Event, relation: str | None, win: float, duration: float) -> tuple[float, float]:
    if relation == "before":
        return max(0.0, e.start - win), e.start
    if relation == "between":
        return max(0.0, e.start - win), min(duration, e.end + win)
    return e.end, min(duration, e.end + win)


# --- strategies ---------------------------------------------------------------------------

def s_summary(c: Ctx) -> list[Pick]:
    n = min(len(c.events), max(8, int(c.k_hint * 1.5)))
    return [_pick(c, best_frame(c, e, "sharp"), e, "S", "coverage", f"coverage of {_span(e)}", 0.0)
            for e in coverage(c, c.events, n)]


def s_steps(c: Ctx) -> list[Pick]:
    evs = [e for e in c.events if e.end - e.start >= 3.0] or c.events
    n = min(20, len(evs))
    return [_pick(c, best_frame(c, e, "sharp"), e, "S", "coverage", f"step at {_span(e)}", 0.0)
            for e in coverage(c, evs, n)]


def _peaks(c: Ctx, tie: bool = True, cap: int = 3) -> list[Event]:
    ranked = _ranked(c)
    if not ranked:
        return []
    if not tie:
        return ranked[:cap]
    top = ranked[0].z
    peaks = [e for e in ranked if e.z >= top * (1 - PEAK_TIE)][:cap] if top > 0 else []
    return sorted(peaks or ranked[:1], key=lambda e: -e.z)


def s_locate(c: Ctx, tie: bool = True, reserve: float | None = COVER_RESERVE) -> list[Pick]:
    peaks = _peaks(c, tie)
    out = []
    for e in peaks:
        i = best_frame(c, e)
        out.append(_pick(c, i, e, "M", "primary", f'best match for "{_probe_label(c)}"'))
        j = neighbour(c, e, i)
        if j is not None:
            out.append(_pick(c, j, e, "M", "context", "neighbouring frame", e.z - 0.01))
    if reserve:
        out += _reserve(c, peaks, reserve)
    return out


def s_detail(c: Ctx) -> list[Pick]:
    ranked = _ranked(c)
    if not ranked:
        return []
    top = ranked[:1] + [e for e in ranked[1:2] if e.z >= ranked[0].z * (1 - PEAK_TIE) and ranked[0].z > 0]
    out = []
    for e in top:
        i = best_frame(c, e)
        out.append(_pick(c, i, e, "L", "primary", f'detail view for "{_probe_label(c)}"'))
        near = [k for k in range(len(c.cands)) if k != i and abs(c.cands[k].t - c.cands[i].t) <= 2.0]
        if near:
            k = max(near, key=lambda k: (c.sharp[k], -c.cands[k].t))
            out.append(_pick(c, k, c.events[c.cands[k].event], "L", "context", "sharpest nearby frame", e.z - 0.01))
    return out + _reserve(c, top)


def s_count(c: Ctx) -> list[Pick]:
    occ = sorted((e for e in c.events if e.z >= Z_COUNT), key=lambda e: e.start)
    merged: list[Event] = []
    for e in occ:
        if merged and e.start - merged[-1].end < MERGE_GAP_S and merged[-1].link != e.id:
            if e.z > merged[-1].z:
                merged[-1] = e
        else:
            merged.append(e)
    merged = sorted(sorted(merged, key=lambda e: (-e.z, e.start))[:20], key=lambda e: e.start)
    tier = "S" if len(merged) > 8 else "M"
    return [_pick(c, best_frame(c, e), e, tier, "primary", f"occurrence {k + 1} of {len(merged)}") for k, e in enumerate(merged)]


def s_order(c: Ctx) -> list[Pick]:
    ranked = _ranked(c)
    if not ranked:
        return []
    a = ranked[0]
    out = [_pick(c, best_frame(c, a), a, "M", "anchor", f'anchor: "{_probe_label(c)}"')]
    lo, hi = window_for(a, c.plan.relation or "after", c.plan.anchor_window_s, c.duration)
    wev = _window_events(c, lo, hi, exclude=(a,))
    for e in coverage(c, wev, max(1, c.k_hint - 1)):
        out.append(_pick(c, best_frame(c, e, "sharp"), e, "M", "context", f"{c.plan.relation or 'after'} anchor", e.z - 0.01))
    return out + _reserve(c, [a])


def s_cause(c: Ctx) -> list[Pick]:
    ranked = _ranked(c)
    if not ranked:
        return []
    a = ranked[0]
    out = [_pick(c, best_frame(c, a), a, "M", "anchor", f'effect: "{_probe_label(c)}"')]
    lo, hi = window_for(a, c.plan.relation or "before", c.plan.anchor_window_s, c.duration)
    wev = _window_events(c, lo, hi, exclude=(a,))
    for e in coverage(c, wev, max(1, c.k_hint - 1)):
        out.append(_pick(c, best_frame(c, e, "sharp"), e, "M", "context", "before anchor", e.z - 0.01))
    before = [k for k in range(len(c.cands)) if c.cands[k].t < a.start]
    if before:
        k = before[-1]
        out.append(_pick(c, k, c.events[c.cands[k].event], "M", "context", "just before effect", a.z - 0.02))
    return out + _reserve(c, [a])


def _probe_event(c: Ctx, p: int) -> Event | None:
    if c.rel.per_probe is None or p >= c.rel.per_probe.shape[1]:
        return None
    z = robust_z(c.rel.per_probe[:, p].astype(np.float64))   # event-level pool is enough to rank
    return c.events[int(np.argmax(z))]


def s_compare(c: Ctx) -> list[Pick]:
    regions: list[tuple[str, float, float, Event | None]] = []
    if len(c.plan.probes) >= 2 and c.rel.per_probe is not None:
        for p in range(2):
            e = _probe_event(c, p)
            if e:
                regions.append((c.plan.probes[p], e.start, e.end, e))
    if len(regions) < 2:
        d = c.duration
        regions = [("start of video", 0.0, 0.1 * d, None), ("end of video", 0.9 * d, d, None)]
    out = []
    for label, a, b, e in regions:
        ev = e or c.events[c.event_at((a + b) / 2)]
        if e:
            i = best_frame(c, e)
        else:
            inr = [k for k in range(len(c.cands)) if a <= c.cands[k].t <= b] or [min(range(len(c.cands)), key=lambda k: abs(c.cands[k].t - (a + b) / 2))]
            i = max(inr, key=lambda k: (c.sharp[k], -c.cands[k].t))
        out.append(_pick(c, i, ev, "M", "anchor", f"compare: {label}"))
        for f in (0.25, 0.75):
            t = a + (b - a) * f
            k = min(range(len(c.cands)), key=lambda k: (abs(c.cands[k].t - t), c.cands[k].t))
            out.append(_pick(c, k, c.events[c.cands[k].event], "M", "context", f"spread: {label}", ev.z - 0.01))
    return out


def s_yesno(c: Ctx) -> list[Pick]:
    ranked = _ranked(c)[:2]
    out = [_pick(c, best_frame(c, e), e, "M", "primary", f'best match for "{_probe_label(c)}"') for e in ranked]
    if c.rel.top_z < Z_CONF_HIGH:
        for e in coverage(c, c.events, 4, exclude=ranked):
            out.append(_pick(c, best_frame(c, e, "sharp"), e, "S", "coverage", f"coverage of {_span(e)}", 0.0))
    return out


def s_last_seen(c: Ctx) -> list[Pick]:
    cands = [e for e in c.events if e.z >= Z_CONF_LOW]
    if not cands:
        return []
    sc = lambda e: c.rhat[e.id] * (1 - RECENCY_W + RECENCY_W * e.end / max(c.duration, 1e-6))
    e = max(cands, key=lambda e: (sc(e), e.end))
    i = best_frame(c, e)
    out = [_pick(c, i, e, "L", "primary", f'last seen: "{_probe_label(c)}"', sc(e))]
    last = e.cands[-1]
    if last != i:
        out.append(_pick(c, last, e, "M", "context", "end of that scene", sc(e) - 0.01))
    nxt = c.events[e.id + 1] if e.id + 1 < len(c.events) else None
    if nxt:
        out.append(_pick(c, nxt.cands[0], nxt, "M", "context", "what follows", sc(e) - 0.02))
    return out + _reserve(c, [e])


def s_speech(c: Ctx) -> list[Pick]:
    idx = sorted(range(len(c.seg_scores)), key=lambda k: (-c.seg_scores[k], k))
    chosen = [k for k in idx if c.seg_scores[k] >= 0.5][:3] or [k for k in idx[:1] if c.seg_scores and c.seg_scores[k] > 0]
    out = []
    for k in chosen:
        s = c.transcript[k]
        t = round(min(max((s["start"] + s["end"]) / 2, 0.0), c.duration), 3)
        e = c.events[c.event_at(t)]
        out.append(Pick(t=t, event=e.id, tier="M", role="primary", why=f"speech: {s['text'][:40]}", score=c.seg_scores[k]))
    return out


def s_window(c: Ctx) -> list[Pick]:
    a, b = c.plan.time_range or (0.0, c.duration)
    n = max(1, c.k_hint)
    ts = [a + (b - a) * (k + 0.5) / n for k in range(n)]
    inr = [k for k in range(len(c.cands)) if a <= c.cands[k].t <= b]
    out = []
    for t in ts:
        if inr:
            k = min(inr, key=lambda k: (abs(c.cands[k].t - t), c.cands[k].t))
            tt = c.cands[k].t
        else:
            tt = round(t, 3)
        out.append(Pick(t=tt, event=c.event_at(tt), tier="M", role="primary", why=f"window {mmss(a)}–{mmss(b)}", score=0.0))
    return out


def zoom_picks(c: Ctx, target: float) -> list[Pick]:
    ts = frames_around(target, ZOOM_HALF_S, ZOOM_N, c.duration)
    return [Pick(t=t, event=c.event_at(t), tier="L", role="zoom", why=f"zoom around {mmss(target)}", score=-abs(t - target)) for t in ts]


def s_followup(c: Ctx, target: float | None) -> list[Pick]:
    return zoom_picks(c, target) if target is not None else s_summary(c)


STRATEGIES = {"summary": s_summary, "steps": s_steps, "locate": s_locate, "detail": s_detail, "attribute": s_detail,
              "count": s_count, "order": s_order, "cause": s_cause, "compare": s_compare, "yesno": s_yesno,
              "last_seen": s_last_seen, "speech": s_speech, "window": s_window}


def fill(c: Ctx, picks: list[Pick]) -> list[Pick]:
    """Top up sparse selections: one frame per event is too few when a video has only a few long events."""
    floor = min(FILL_MAX, math.ceil(c.duration / FILL_GAP_S))
    out = list(picks)
    gap = lambda k: min((abs(c.cands[k].t - p.t) for p in out), default=c.duration)
    while c.cands and len(out) < floor:
        k = max(range(len(c.cands)), key=lambda k: (gap(k), c.sharp[k], -c.cands[k].t))
        if gap(k) < PICK_DEDUP_S:
            break
        out.append(_pick(c, k, c.events[c.cands[k].event], "S", "coverage", "fills a gap", -1.0))
    return out


def run_strategy(c: Ctx, target: float | None = None) -> list[Pick]:
    """One plan (not multi). Applies the low-confidence override and zero-hit fallback."""
    intent = c.plan.intent
    if intent == "followup":
        return s_followup(c, target)
    if intent in LOW_CONF_INTENTS and c.rel.confidence == "low" and c.events:
        c.notes.append("low confidence — no strong visual match; consider --zoom or different probes")
        return fill(c, s_locate(c, tie=False, reserve=0.5))
    picks = STRATEGIES[intent](c)
    if not picks and intent in ("count", "last_seen", "yesno") and c.events:
        c.notes.append("no event above threshold — showing top matches plus coverage (low confidence)")
        return fill(c, s_locate(c, tie=False, reserve=0.5))
    return fill(c, picks) if intent in FILL_INTENTS else picks
