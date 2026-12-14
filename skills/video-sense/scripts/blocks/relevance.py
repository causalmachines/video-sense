"""Relevance + confidence (§5 Step 12)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .params import BOOST_WEIGHT, Z_CONF_HIGH, Z_CONF_LOW, Z_MIN_SCALE


@dataclass
class Rel:
    confidence: str = "low"
    top_z: float = 0.0
    rep_sim: dict = field(default_factory=dict)        # candidate index -> max cosine over probes
    per_probe: np.ndarray | None = None                # (n_events, n_probes) raw cosine
    has_sem: bool = False


def robust_z(rel: np.ndarray, pool: np.ndarray | None = None) -> np.ndarray:
    """(r - median) / max(1.4826*MAD, Z_MIN_SCALE). The pool (default: rel) sets median/MAD; using rep-level
    scores keeps the statistic meaningful when a video has only a handful of events."""
    pool = rel if pool is None else pool
    med = np.median(pool)
    mad = max(1.4826 * np.median(np.abs(pool - med)), Z_MIN_SCALE)
    return (rel - med) / mad


def confidence_of(top_z: float) -> str:
    return "high" if top_z >= Z_CONF_HIGH else "medium" if top_z >= Z_CONF_LOW else "low"


def score(events, sem: np.ndarray | None, sem_rows: list[int], probe_emb: np.ndarray | None) -> Rel:
    """Fill e.rel / e.z (boost must already be set). probe_emb: (P, D) L2-normalised or None."""
    r = Rel()
    if sem is not None and probe_emb is not None and len(sem_rows) and len(probe_emb):
        S = sem.astype(np.float32) @ probe_emb.astype(np.float32).T          # (M, P)
        row_of = {c: k for k, c in enumerate(sem_rows)}
        r.has_sem = True
        r.rep_sim = {c: float(S[k].max()) for c, k in row_of.items()}
        r.per_probe = np.zeros((len(events), S.shape[1]), np.float32)
        for e in events:
            rows = [row_of[c] for c in e.reps if c in row_of]
            if rows:
                e.rel = float(S[rows].max())
                r.per_probe[e.id] = S[rows].max(0)
            else:
                e.rel = 0.0
        z = robust_z(np.array([e.rel for e in events]), pool=np.array(list(r.rep_sim.values())))
        for e, zz in zip(events, z):
            e.z = float(zz) + BOOST_WEIGHT * e.boost
    else:
        for e in events:
            e.rel = 0.0
            e.z = BOOST_WEIGHT * e.boost
    r.top_z = max((e.z for e in events), default=0.0)
    r.confidence = confidence_of(r.top_z) if (r.has_sem or r.top_z > 0) else "low"
    return r


def r_hat(events) -> np.ndarray:
    z = np.array([e.z for e in events], dtype=np.float64)
    return (z - z.min()) / (z.max() - z.min() + 1e-6) if len(z) else z
