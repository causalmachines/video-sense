import argparse

import pytest

from blocks import router
from blocks.router import fallback_route, validate_plan

CASES = [
    ("how many times does she pick up the cup", "count"), ("count the red cars", "count"), ("how often does it beep", "count"),
    ("what happens after the click", "order"), ("what did he do next", "order"), ("and then what", "order"),
    ("why did the payment fail", "cause"), ("what caused the crash", "cause"), ("what led to the spill", "cause"),
    ("what changed between the two screens", "compare"), ("compare the first and last states", "compare"), ("difference here", "compare"),
    ("where did I leave my keys", "last_seen"), ("when was the last time he was seen", "last_seen"), ("where did she put the bag", "last_seen"),
    ("what did she say about the deadline", "speech"), ("did he mention pricing", "speech"), ("who talked about the roadmap", "speech"),
    ("summarize this video", "summary"), ("give me an overview", "summary"), ("what is this about", "summary"),
    ("what are the steps", "steps"), ("how to make the sauce", "steps"), ("list the procedure", "steps"),
    ("what colour is the car", "attribute"), ("what is he wearing", "attribute"), ("what brand is the laptop", "attribute"),
    ("what's the error code", "detail"), ("read the label", "detail"), ("what is the text on screen", "detail"),
    ("is the door open", "yesno"), ("does she wave", "yesno"), ("are there two people", "yesno"),
    ("find the whiteboard", "locate"), ("whiteboard drawing", "locate"), ("blue backpack", "locate"),
]


@pytest.mark.parametrize("q,intent", CASES)
def test_fallback_intents(q, intent):
    assert fallback_route(q, 600).intent == intent


def test_window_and_followup():
    p = fallback_route("what happens at 3:20", 600)
    assert p.intent == "window" and p.time_range == (195.0, 205.0)
    assert fallback_route("zoom in on that frame", 600, has_last_answer=True).intent == "followup"
    assert fallback_route("zoom in on that frame", 600, has_last_answer=False).intent != "followup"


def test_fallback_never_multi_and_sets_relation():
    assert fallback_route("why did it fail and what then", 100).intent in ("order", "cause")
    assert fallback_route("what happens after login", 100).relation == "after"
    assert fallback_route("why did it fail", 100).relation == "before"


def test_validate_repairs():
    p, notes = validate_plan({"intent": "cause", "probes": ["x", "red error message in a terminal", "a" * 90], "anchor_window_s": 9999,
                              "time_range": [-5, 9999], "budget_tokens": 5}, 100, "why failed")
    assert p.probes == ["red error message in a terminal"]
    assert p.anchor_window_s == 300 and p.time_range == (0.0, 100) and p.budget_tokens == 200 and p.relation == "before"
    assert notes


def test_validate_bad_intent_and_empty_probes():
    assert validate_plan({"intent": "nope"}, 100)[0] is None
    p, _ = validate_plan({"intent": "locate", "probes": []}, 100, "where is the blue backpack")
    assert p.probes


def test_multi_rules():
    raw = {"intent": "multi", "sub_plans": [{"intent": "multi"}, {"intent": "steps"}, {"intent": "summary"}, {"intent": "summary"}]}
    p, _ = validate_plan(raw, 100, "q")
    assert len(p.sub_plans) == 3 and p.sub_plans[0].intent == "locate"
    p, _ = validate_plan({"intent": "multi", "sub_plans": []}, 100, "q")
    assert p.intent == "locate"


def test_route_precedence():
    a = argparse.Namespace(question="why did it fail", plan="not json", budget=None, detail="normal", start=None, end=None)
    p = router.route(a, 100)
    assert p.source == "fallback" and p.intent == "cause" and any("fallback" in n for n in p.notes)
    a = argparse.Namespace(question="x", plan='{"intent":"detail","probes":["error dialog with code"]}', budget=5000, detail="normal", start=None, end=None)
    p = router.route(a, 100)
    assert p.source == "claude" and p.detail == "high" and p.budget_tokens == 5000
    a = argparse.Namespace(question="x", plan=None, budget=None, detail="normal", start=10.0, end=20.0)
    assert router.route(a, 100).time_range == (10.0, 20.0)
