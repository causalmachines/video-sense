import json

from synth import make_ctx

from blocks import report, strategies as st
from blocks.pack import pack
from blocks.types import Plan


def _build(json_mode):
    c = make_ctx("locate")
    picks, _ = pack(st.run_strategy(c), c.plan, 1920, 1080)
    for i, p in enumerate(picks):
        p.path = f"/abs/f{i:02d}.jpg"
    return report.build("demo.mp4", {"duration": 60.0, "width": 1920, "height": 1080}, True, 0.0, c.plan,
                        {"level": c.rel.confidence, "top_z": c.rel.top_z}, picks, 1000, c.events, ["n1"],
                        [{"start": 31.0, "end": 33.0, "text": "click Pay"}], True, json_mode=json_mode)


def test_markdown_layout():
    md = _build(False)
    heads = [ln for ln in md.splitlines() if ln.startswith("#")]
    assert heads == ["# video-sense report", "## Frames — open every path with the Read tool", "## Events (top 10 by relevance)",
                     "## Transcript (matching lines)", "## Next steps for Claude"]
    lines = md.splitlines()
    assert lines[1].startswith("- Source: demo.mp4 · 01:00 · 1920×1080 · index: cached")
    assert lines[2].startswith("- Plan: intent=locate · source=claude")
    assert lines[3].startswith("- Confidence:") and lines[4].startswith("- Frames:")
    assert lines[5].startswith("- Token savings: saved ") and lines[6] == "- Note: n1"
    frames = [ln for ln in lines if ln[:2].rstrip(".").isdigit() and "`/abs" in ln]
    assert frames and all("— " in ln for ln in frames)


def test_json_shape():
    d = _build(True)
    assert set(d) == {"source", "duration", "index", "plan", "confidence", "frames", "tokens", "notes", "transcript"}
    assert set(d["frames"][0]) == {"path", "t", "event", "tier", "role", "z", "why"}
    json.dumps(d)


def test_native_comparison():
    assert report.native_tokens(10, 640, 360) == 10 * 23 * 13                # small frames are not shrunk
    assert report.native_tokens(1, 3840, 2160) <= 1568                       # large ones respect the cap
    assert "saved ~9.0k tokens (90%)" in report.savings_line(1000, 10000)
    assert "MORE" in report.savings_line(1200, 1000)
    d = _build(True)["tokens"]
    assert d["saved"] == d["native"] - d["images"]


def test_baseline_table():
    assert [report.auto_frames(x) for x in (10, 20, 45, 120, 400, 5000)] == [12, 20, 40, 60, 80, 100]
    assert report.baseline_tokens(10, 1920, 1080) == 12 * 209
