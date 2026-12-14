import pytest
from synth import make_ctx

from blocks import strategies as st
from blocks.types import Plan


def run(intent, **kw):
    c = make_ctx(intent, **kw.pop("ctx", {}))
    c.plan = Plan(intent=intent, probes=c.plan.probes, **kw)
    return c, st.run_strategy(c)


def roles(picks):
    return {p.role for p in picks}


def test_locate_primary_in_hot_event_plus_reserve():
    c, picks = run("locate")
    prim = [p for p in picks if p.role == "primary"]
    assert prim and all(30 <= p.t < 40 for p in prim) and prim[0].tier == "M"
    assert "coverage" in roles(picks) and all(p.tier == "S" for p in picks if p.role == "coverage")


def test_detail_is_large_tier_with_reserve():
    c, picks = run("detail")
    assert {p.tier for p in picks if p.role == "primary"} == {"L"} and "coverage" in roles(picks)


def test_count_no_reserve_and_merges():
    c = make_ctx("count", n_events=8, hot=3)
    for e in c.events:
        e.z = 5.0 if e.id in (2, 3, 6) else 0.1           # 2 and 3 are adjacent -> merged
    picks = st.run_strategy(c)
    assert len(picks) == 2 and roles(picks) == {"primary"}


def test_order_and_cause_windows():
    c, picks = run("order", anchor_window_s=20.0, relation="after")
    anchor = [p for p in picks if p.role == "anchor"][0]
    assert 30 <= anchor.t < 40 and any(p.t >= 40 and p.role == "context" for p in picks)
    c, picks = run("cause", anchor_window_s=20.0, relation="before")
    assert any(p.t < 30 and p.role == "context" for p in picks)


def test_summary_and_steps_all_s_coverage():
    for intent in ("summary", "steps"):
        _, picks = run(intent, ctx={"n_events": 10})
        assert roles(picks) == {"coverage"} and {p.tier for p in picks} == {"S"}


def test_yesno_adds_coverage_when_unsure():
    c = make_ctx("yesno")
    c.rel.top_z = 1.0
    picks = st.run_strategy(c)
    assert "coverage" in roles(picks)
    c = make_ctx("yesno")
    c.rel.top_z = 9.0
    assert "coverage" not in roles(st.run_strategy(c))


def test_last_seen_prefers_late_events():
    c = make_ctx("last_seen")
    for e in c.events:
        e.z = 4.0
    c.rhat[:] = 1.0
    picks = st.run_strategy(c)
    prim = [p for p in picks if p.role == "primary"][0]
    assert prim.tier == "L" and prim.t >= 50


def test_low_confidence_override():
    c = make_ctx("cause")
    for e in c.events:
        e.z = 0.1
    c.rel.confidence = "low"
    picks = st.run_strategy(c)
    assert any("low confidence" in n for n in c.notes) and "coverage" in roles(picks)


def test_compare_two_probes_and_default_halves():
    c, picks = run("compare")
    assert len([p for p in picks if p.role == "anchor"]) == 2
    c = make_ctx("compare", probes=("one thing",))
    picks = st.run_strategy(c)
    assert len([p for p in picks if p.role == "anchor"]) == 2


def test_window_even_spacing_and_zoom():
    c = make_ctx("window", k_hint=4)
    c.plan.time_range = (10.0, 30.0)
    assert all(10 <= p.t <= 30 for p in st.run_strategy(c))
    z = st.zoom_picks(make_ctx("followup"), 40.0)
    assert len(z) == 6 and all(35 <= p.t <= 45 for p in z) and {p.tier for p in z} == {"L"}


def test_speech_uses_segments():
    c = make_ctx("speech")
    c.transcript = [{"start": 10, "end": 14, "text": "a"}, {"start": 40, "end": 44, "text": "b"}]
    c.seg_scores = [0.2, 0.9]
    picks = st.run_strategy(c)
    assert len(picks) == 1 and picks[0].t == 42.0


@pytest.mark.parametrize("intent", list(st.STRATEGIES))
def test_determinism(intent):
    a = [(p.t, p.tier, p.role) for p in st.run_strategy(make_ctx(intent))]
    b = [(p.t, p.tier, p.role) for p in st.run_strategy(make_ctx(intent))]
    assert a == b


def test_reserve_only_where_marked():
    for intent in ("count", "compare", "speech", "window", "summary"):
        c = make_ctx(intent)
        c.transcript, c.seg_scores = [{"start": 1, "end": 3, "text": "t"}], [1.0]
        assert not [p for p in st.run_strategy(c) if p.role == "coverage" and intent in ("count", "compare", "speech", "window")]
