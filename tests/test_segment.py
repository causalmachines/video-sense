import numpy as np

from blocks.segment import boundaries, mean_fast, segment
from blocks.types import Cand


def _make(order, per):
    rng = np.random.default_rng(0)
    cands, E = [], []
    for i in range(len(order) * per):
        v = np.eye(8)[order[i // per]] + rng.normal(0, 0.01, 8)
        E.append(v / np.linalg.norm(v))
        cands.append(Cand(i, float(i), "x", "dense"))
    return cands, np.array(E)


def test_three_events():
    cands, E = _make([0, 1, 2], 10)
    ev = segment(cands, E, np.ones(30), 30.0)
    assert [e.start for e in ev] == [0.0, 10.0, 20.0] and ev[-1].end == 30.0


def test_returning_scene_link_and_determinism():
    cands, E = _make([0, 1, 0, 1], 10)
    a = [(e.start, e.link, e.reps) for e in segment(cands, E, np.ones(40), 40.0)]
    cands2, E2 = _make([0, 1, 0, 1], 10)
    b = [(e.start, e.link, e.reps) for e in segment(cands2, E2, np.ones(40), 40.0)]
    assert a == b and a[2][1] == 0 and a[3][1] == 1


def test_dropped_frames_do_not_hide_boundaries():
    # only the frames that survived the redundancy filter: one per scene, at 0, 20 and 40 s
    cands = [Cand(i, float(i * 20), "x", "dense") for i in range(3)]
    ev = segment(cands, np.eye(8)[:3], np.ones(3), 60.0)
    assert [(e.start, e.end) for e in ev] == [(0.0, 20.0), (20.0, 40.0), (40.0, 60.0)]


def test_hard_cuts_survive_a_short_clip():
    cands = [Cand(i, float(i), "x", "dense") for i in range(12)]
    E = np.eye(8)[[0] * 4 + [1] * 4 + [2] * 4]
    assert [e.start for e in segment(cands, E, np.ones(12), 12.0)] == [0.0, 4.0, 8.0]


def test_long_events_are_split():
    cands = [Cand(i, float(i), "x", "dense") for i in range(150)]
    E = np.tile(np.eye(8)[0], (150, 1))
    ev = segment(cands, E, np.ones(150), 150.0)
    assert all(e.end - e.start <= 60.0 for e in ev) and len(ev) == 3


def test_no_fast_model_fixed_windows():
    cands = [Cand(i, float(i), "x", "dense") for i in range(35)]
    ev = segment(cands, None, np.ones(35), 35.0)
    assert [e.start for e in ev] == [0.0, 10.0, 20.0, 30.0] and mean_fast(ev, None) is None
    assert len(ev[0].reps) == 3


def test_rep_counts_by_length():
    cands = [Cand(i, i * 0.5, "x", "dense") for i in range(4)]
    assert len(segment(cands, np.tile(np.eye(8)[0], (4, 1)), np.ones(4), 2.0)[0].reps) == 1
    assert boundaries(np.eye(8)[:2], np.array([0.0, 1.0])) == [0]
