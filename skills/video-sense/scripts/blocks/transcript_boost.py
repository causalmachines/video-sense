from __future__ import annotations

import re

from .params import BOOST_WIN_S

STOP = frozenset("a an the is are was were be to of in on at for and or but with what when where why how did does do this that it i you he she they".split())


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOP and len(w) > 2}


def seg_scores(transcript: list[dict], question: str, probes: list[str]) -> list[float]:
    q = words(question)
    for p in probes:
        q |= words(p)
    return [len(q & words(s["text"])) / max(1, len(q)) for s in transcript]


def event_boost(events, transcript: list[dict], scores: list[float]) -> None:
    for e in events:
        near = [sc for s, sc in zip(transcript, scores)
                if s["end"] >= e.start - BOOST_WIN_S and s["start"] <= e.end + BOOST_WIN_S]
        e.boost = max(near, default=0.0)
