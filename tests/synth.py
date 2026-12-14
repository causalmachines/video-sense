"""Synthetic Index-like data (no models, no ffmpeg) for strategy / pack / report tests."""
import numpy as np

from blocks.relevance import Rel, r_hat
from blocks.strategies import Ctx
from blocks.types import Cand, Event, Plan


def make_ctx(intent="locate", n_events=6, ev_len=10.0, hot=3, probes=("red error dialog",), k_hint=8, **plan_kw):
    """n_events events of ev_len seconds, 4 candidates each; event `hot` is the relevant one."""
    cands, events = [], []
    for e in range(n_events):
        ids = []
        for j in range(4):
            i = len(cands)
            cands.append(Cand(i=i, t=e * ev_len + j * ev_len / 4, thumb=f"thumbs/c_{i:06d}.jpg", src="dense", event=e))
            ids.append(i)
        events.append(Event(id=e, start=e * ev_len, end=(e + 1) * ev_len, cands=ids, reps=[ids[0], ids[2]]))
    rep_sim = {}
    for e in events:
        for r in e.reps:
            rep_sim[r] = 0.30 if e.id == hot else 0.05 + 0.001 * e.id
        e.rel = max(rep_sim[r] for r in e.reps)
    rel_arr = np.array([e.rel for e in events])
    from blocks.relevance import robust_z, confidence_of
    for e, z in zip(events, robust_z(rel_arr)):
        e.z = float(z)
    rel = Rel(rep_sim=rep_sim, has_sem=True, top_z=max(e.z for e in events), per_probe=np.stack([rel_arr, rel_arr[::-1]], 1))
    rel.confidence = confidence_of(rel.top_z)
    rng = np.random.default_rng(1)
    mf = rng.normal(size=(n_events, 16)).astype(np.float32)
    mf /= np.linalg.norm(mf, axis=1, keepdims=True)
    plan = Plan(intent=intent, probes=list(probes), **plan_kw)
    sharp = np.arange(len(cands), dtype=np.float32)
    return Ctx(events, cands, sharp, n_events * ev_len, mf, rel, plan, k_hint)
