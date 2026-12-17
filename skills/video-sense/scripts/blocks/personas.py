"""Personas: how a video is sampled and which frames matter, depending on who is asking and why.

The intent says what is being asked; the persona says what kind of video it is. A persona changes
sampling (when the index is built), the default budget, and, for the intents listed in `own_intents`,
the selection algorithm. Every other intent uses the normal strategy from strategies.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import params as P
from .types import Pick, mmss


@dataclass(frozen=True)
class Persona:
    name: str
    fps: float = P.DENSE_FPS
    thumb_w: int = P.THUMB_W
    patch_px: int = P.PATCH_PX
    diff_thr: float = P.PATCH_DIFF_THR
    sharpest_per_s: bool = False          # sample at fps, keep only the sharpest frame of each second
    max_cands: int = P.MAX_CANDS
    budget: int | None = None             # None: the configured budget
    detail: str | None = None
    own_intents: frozenset = frozenset()
    transcript_lines: int = 12
    text_check: bool = False              # size each frame by what OCR can still read (textfit.py)
    segment: bool = True                  # event segmentation with the fast image model
    models: tuple = ("fast",)             # installed for this persona
    ocr: bool = False                     # install the OCR package
    answer: str = ""                      # tells Claude what shape the answer should take

    @property
    def index_signature(self) -> str:
        """Empty when indexing is identical to generic, so those indexes are shared."""
        def key(x):
            return (x.fps, x.thumb_w, x.patch_px, x.diff_thr, x.sharpest_per_s, x.max_cands, x.segment)
        mine, base = key(self), key(Persona("generic"))
        return "" if mine == base else repr(mine)


PERSONAS = {p.name: p for p in (
    Persona("generic", models=("fast", "siglip-b16")),
    Persona("developer", fps=5.0, thumb_w=640, diff_thr=6.0, max_cands=1500, budget=8000, detail="high",
            text_check=True, ocr=True, transcript_lines=200,
            own_intents=frozenset({"summary", "steps"}),
            answer="Write numbered reproduction steps in order, each with its [mm:ss] and what changed on screen. "
                   "Then give expected and actual behaviour. Quote on-screen text exactly; mark anything you infer."),
    Persona("student", thumb_w=640, budget=6000, own_intents=frozenset({"summary", "steps"}), transcript_lines=200,
            answer="Write notes by topic with [mm:ss], then decisions and action items. "
                   "Include an owner or date only if it is said or shown."),
    Persona("egocentric", models=("fast", "siglip-b16"), fps=4.0, diff_thr=14.0, sharpest_per_s=True,
            answer="Answer briefly with the [mm:ss] and where in the scene it is. Say so if it is not visible."),
    Persona("surveillance", max_cands=1500, budget=4000, own_intents=frozenset({"summary", "steps", "count", "yesno"}),
            answer="Give an event log: [start-end] and what happened. Describe only what is visible; "
                   "do not identify people. State that motion between sampled frames can be missed."),
)}

DEFAULT = "generic"


def get(name: str | None) -> Persona:
    return PERSONAS.get(name or DEFAULT, PERSONAS[DEFAULT])


# --- selection ----------------------------------------------------------------------------

QUIET_S = 0.8            # developer: a gap this long separates two actions
REPLACED_FRAC = 0.3      # student: this share of existing content changing means a new slide
SCREEN_FRAC = 0.5        # student: as does this share of the whole screen changing
MOTION_DIFF = 20.0       # surveillance: patch difference from the background that counts as activity
MOTION_GAP_S = 3.0       # surveillance: quieter gaps than this stay inside one episode
FAINT_DIFF = 30          # developer: weaker pixel changes (hover highlights, compression noise) are ignored
POINTER_W, POINTER_H = 15, 24   # developer: the largest mouse pointer, in pixels of a 1280-wide screen


def _means(paths: list[str], patch_px: int):
    import numpy as np
    from .candidates import patch_means
    return np.stack([patch_means(p, patch_px) for p in paths])


def _changed_fraction(a, b, thr: float) -> float:
    import numpy as np
    return float((np.abs(a - b).max(axis=-1) > thr).mean())


def _new_slide(before, after, thr: float) -> bool:
    """A new slide replaces what was there; a new bullet only adds to it."""
    import numpy as np
    background = np.median(before.reshape(-1, before.shape[-1]), axis=0)
    content = np.abs(before - background).max(axis=-1) > thr
    changed = np.abs(after - before).max(axis=-1) > thr
    replaced = float(changed[content].mean()) if content.any() else 0.0
    return replaced > REPLACED_FRAC or float(changed.mean()) > SCREEN_FRAC


def _top_chronological(groups: list, weight, n: int) -> list:
    """The n heaviest groups, always including the first and last, in time order."""
    if len(groups) <= n:
        return groups
    keep = {0, len(groups) - 1} if n >= 2 else set()
    for i in sorted(range(len(groups)), key=lambda i: -weight(groups[i])):
        if len(keep) >= n:
            break
        keep.add(i)
    return [groups[i] for i in sorted(keep)]


def _pick(c, i: int, role: str, why: str, score: float, tier: str = "M") -> Pick:
    return Pick(t=c.cands[i].t, event=c.cands[i].event, tier=tier, role=role, why=why[:60], score=score)


def _blobs(mask) -> list[tuple[int, int]]:
    """(width, height) of each connected group of changed pixels."""
    todo = set(zip(*(axis.tolist() for axis in mask.nonzero())))
    out = []
    while todo:
        stack = [todo.pop()]
        ys, xs = [stack[0][0]], [stack[0][1]]
        while stack:
            y, x = stack.pop()
            for near in ((y + dy, x + dx) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)):
                if near in todo:
                    todo.remove(near)
                    stack.append(near)
                    ys.append(near[0])
                    xs.append(near[1])
        out.append((max(xs) - min(xs) + 1, max(ys) - min(ys) + 1))
    return out


def only_pointer_moved(a: str, b: str) -> bool:
    """True if two thumbnails differ by nothing more than a mouse pointer (or not visibly at all).

    A pointer that moved leaves at most two small, narrow blobs. A checkbox is wider than a pointer and
    typed words form a long blob, so both count as changes.
    """
    import numpy as np
    from PIL import Image
    x, y = (np.asarray(Image.open(p).convert("RGB"), dtype=np.int16) for p in (a, b))
    mask = np.abs(x - y).max(axis=-1) > FAINT_DIFF
    if mask.mean() > 0.01:                        # far too much for a pointer; skip the blob search
        return False
    scale = x.shape[1] / 1280
    blobs = _blobs(mask)
    return len(blobs) <= 2 and all(w <= POINTER_W * scale and h <= POINTER_H * scale for w, h in blobs)


def repro_picks(c, thumbs: list[str], persona: Persona) -> list[Pick]:
    """Developer: group bursts of screen changes into actions; show the screen before and after each."""
    n = len(c.cands)
    if n == 1:
        return [_pick(c, 0, "primary", "the screen never changes", 1.0)]
    m = _means(thumbs, persona.patch_px)
    bursts: list[list[int]] = []
    for i in range(1, n):
        if bursts and c.cands[i].t - c.cands[bursts[-1][-1]].t <= QUIET_S:
            bursts[-1].append(i)
        else:
            bursts.append([i])

    # drop "actions" that were only the mouse moving, before they compete for the budget
    bursts = [b for b in bursts if not only_pointer_moved(thumbs[b[0] - 1], thumbs[b[-1]])]
    if not bursts:
        c.notes.append("only the mouse pointer moved")
        return [_pick(c, n - 1, "primary", "the screen does not change", 1.0)]

    def size(b):
        return sum(_changed_fraction(m[i], m[i - 1], persona.diff_thr) for i in b)

    # about two frames per action
    chosen = _top_chronological(bursts, size, max(1, c.k_hint // 2))
    frames: dict[int, list] = {}                  # one frame can end one action and start the next
    for k, b in enumerate(chosen, 1):
        for i, label in ((b[0] - 1, f"before action {k}"), (b[-1], f"after action {k}")):
            labels, score = frames.setdefault(i, [[], 0.0])
            frames[i] = [labels + [label], max(score, size(b))]
    merged: list[list] = []                        # near-identical frames collapse into the later one
    for i, (labels, score) in sorted(frames.items()):
        if merged and only_pointer_moved(thumbs[merged[-1][0]], thumbs[i]):
            merged[-1] = [i, merged[-1][1] + labels, max(score, merged[-1][2])]
        else:
            merged.append([i, labels, score])
    out = [_pick(c, i, "primary", ", ".join(labels), score) for i, labels, score in merged]
    out[-1].tier, out[-1].why = "L", f"final state, {out[-1].why}"[:60]
    if len(chosen) < len(bursts):
        c.notes.append(f"showing {len(chosen)} of {len(bursts)} screen changes; raise --budget or use --start/--end")
    return out


def slide_picks(c, thumbs: list[str], persona: Persona) -> list[Pick]:
    """Student / meeting: one frame per slide or board state, taken when it is most complete."""
    m = _means(thumbs, persona.patch_px)
    states: list[list[int]] = [[0]]
    for i in range(1, len(c.cands)):
        if _new_slide(m[i - 1], m[i], persona.diff_thr):
            states.append([i])
        else:
            states[-1].append(i)          # small additions (a new bullet) stay in the same state

    def held(s):
        end = c.cands[s[-1] + 1].t if s[-1] + 1 < len(c.cands) else c.duration
        return end - c.cands[s[0]].t

    stable = [s for s in states if held(s) >= 3.0] or states      # skip transitions
    chosen = _top_chronological(stable, held, max(1, c.k_hint))
    return [_pick(c, s[-1], "primary", f"slide or screen shown from {mmss(c.cands[s[0]].t)}", held(s)) for s in chosen]


def motion_picks(c, thumbs: list[str], persona: Persona) -> list[Pick]:
    """Surveillance: compare against the usual background and report every episode of activity."""
    import numpy as np
    m = _means(thumbs, persona.patch_px)
    ends = [c.cands[i + 1].t if i + 1 < len(c.cands) else c.duration for i in range(len(c.cands))]
    hold = np.array([max(e - x.t, 1e-3) for x, e in zip(c.cands, ends)])
    # background = per-value median over time: each kept frame counts for as long as it stayed on screen
    order = np.argsort(m, axis=0)
    cum = np.cumsum(hold[order], axis=0)
    mid = np.argmax(cum >= hold.sum() / 2, axis=0)
    values = np.take_along_axis(m, order, axis=0)
    background = np.take_along_axis(values, mid[None], axis=0)[0]
    activity = [_changed_fraction(x, background, MOTION_DIFF) for x in m]

    episodes: list[list[int]] = []
    for i, a in enumerate(activity):
        if a <= 0:
            continue
        if episodes and c.cands[i].t - ends[episodes[-1][-1]] < MOTION_GAP_S:
            episodes[-1].append(i)
        else:
            episodes.append([i])
    if not episodes:
        c.notes.append("no activity against the background was detected; showing coverage frames")
        step = max(1, len(c.cands) // 4)
        return [_pick(c, i, "coverage", "background, no activity detected", 0.0, "S") for i in range(0, len(c.cands), step)][:4]

    def peak(e):
        return max(e, key=lambda i: activity[i])

    per = max(1, min(3, c.k_hint // len(episodes)))
    chosen = _top_chronological(episodes, lambda e: activity[peak(e)], max(1, c.k_hint // per))
    out = []
    for k, e in enumerate(chosen, 1):
        frames = [peak(e), e[0], e[-1]][:per]
        span = f"{mmss(c.cands[e[0]].t)}-{mmss(ends[e[-1]])}"
        for i in dict.fromkeys(frames):
            out.append(_pick(c, i, "primary", f"activity {k} of {len(chosen)}, {span}", activity[peak(e)]))
    if len(chosen) < len(episodes):
        c.notes.append(f"showing {len(chosen)} of {len(episodes)} activity episodes; raise --budget or use --start/--end")
    return out


SELECTORS = {"developer": repro_picks, "student": slide_picks, "surveillance": motion_picks}
