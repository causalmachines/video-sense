from types import SimpleNamespace

from blocks import cache, personas, pipeline
from blocks.router import NEEDS_PROBES, pipeline_request


def build(name, raw=None, intents=("summary",)):
    return pipeline.build(personas.get(name), raw, list(intents), NEEDS_PROBES)


def test_defaults_follow_persona_and_intent():
    assert build("generic").match is False and build("generic", intents=["locate"]).match is True
    assert build("developer").persona.text_check and not build("generic").persona.text_check
    assert cache.persona_key("k", build("generic").persona) == "k"


def test_router_choices_apply_and_change_the_index_only_when_needed():
    p = build("generic", {"dedup": "strict", "resize": "small", "segment": False, "match": False})
    assert p.persona.diff_thr == 16.0 and p.segment is False and p.resize == "small"
    assert cache.persona_key("k", p.persona) != "k"
    assert cache.persona_key("k", build("generic", {"resize": "full"}).persona) == "k"
    assert not build("developer", {"resize": "small"}).persona.text_check


def test_bad_values_are_repaired():
    p = build("generic", {"dedup": "extreme", "resize": 3, "match": False}, ["locate"])
    assert (p.dedup, p.resize, p.match) == ("default", "auto", True) and len(p.notes) == 3


def test_request_is_read_before_indexing():
    args = SimpleNamespace(zoom=None, question="summarize", plan='{"intent":"multi","sub_plans":[{"intent":"locate"}],"pipeline":{"dedup":"light"}}')
    assert pipeline_request(args) == ({"dedup": "light"}, ["locate"])
    assert pipeline_request(SimpleNamespace(zoom=None, question="summarize", plan=None)) == (None, ["summary"])
