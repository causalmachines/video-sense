import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
import learn_pipelines as lp  # noqa: E402
import pipeline_metrics as pm  # noqa: E402


def test_words_and_recall():
    w = pm.words(["Start/stop recording", "Alt + R", "ok"])
    assert w == {"start", "stop", "recording", "alt"}              # words of 3+ letters
    assert pm.text_recall(w, {"start", "stop"}) == 0.5
    assert pm.text_recall(set(), {"x"}) == 1.0


def test_visual_quality_rewards_covering_every_scene():
    rng = np.random.default_rng(0)
    scenes = rng.normal(size=(3, 32))
    ref = np.vstack([np.tile(scenes[i], (5, 1)) + rng.normal(scale=0.01, size=(5, 32)) for i in range(3)])
    all_scenes = pm.visual_quality(ref, ref[[0, 5, 10]])
    one_scene = pm.visual_quality(ref, ref[[0]])
    assert all_scenes > 0.95 and one_scene < 0.6
    assert pm.visual_quality(ref, ref[:0]) == 0.0
    assert pm.visual_quality(np.ones((4, 8)), np.ones((1, 8))) <= 1.0     # a static video does not break the centring


def test_combine_uses_text_only_when_present():
    assert pm.combine(0.8, None) == 0.8
    assert pm.combine(0.8, 0.4) == pytest.approx(0.6)


def _rec(video, vtype, dedup, resize, tokens, quality, text=None):
    cfg = {"persona": "generic", "dedup": dedup, "resize": resize, "segment": True, "match": False}
    return {"video": video, "type": vtype, "config": cfg, "tokens": tokens, "native": 10000, "quality": quality, "text": text}


def test_learn_picks_cheapest_within_tolerance():
    recs = []
    for v in ("a", "b"):
        recs += [_rec(v, "screen", "default", "auto", 5000, 0.90), _rec(v, "screen", "light", "auto", 4000, 0.93),
                 _rec(v, "screen", "medium", "auto", 2000, 0.92), _rec(v, "screen", "strict", "auto", 600, 0.70)]
    L = pm.learn(recs, tolerance=0.02)["screen"]
    assert L["best"]["config"]["dedup"] == "medium"             # 0.92 is within 0.02 of 0.93 and much cheaper
    assert L["default"]["tokens"] == 5000 and L["videos"] == 2
    assert [c["config"]["dedup"] for c in L["frontier"]] == ["strict", "medium", "light"]
    assert L["effects"]["dedup"]["strict"]["tokens"] == 600
    assert pm.learn(recs, tolerance=0.30)["screen"]["best"]["config"]["dedup"] == "strict"


def test_choose_needs_enough_videos():
    recs = [_rec("a", "x", "light", "auto", 1000, 0.9), _rec("a", "x", "medium", "auto", 500, 0.9), _rec("b", "x", "light", "auto", 1000, 0.9)]
    configs = pm.aggregate(recs)["x"]
    assert pm.choose(configs, min_videos=2)["config"]["dedup"] == "light"


def test_config_grid_and_json_parsing():
    grid = lp.configs_for("developer", ocr_ok=True)
    assert len(grid) == 16 + 1 + 3 and len({pm.config_name(c) for c in grid}) == len(grid)
    assert len(lp.configs_for("developer", ocr_ok=False)) == 19
    assert lp.parse_json('warning text\n{"tokens": {"images": 5}}\n') == {"tokens": {"images": 5}}
    assert lp.parse_json("no json here") is None


def test_skill_files_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(lp, "LEARNED", tmp_path / "learned")
    recs = [_rec(v, "screen", d, "auto", t, q) for v in ("a", "b") for d, t, q in (("default", 5000, 0.9), ("medium", 2000, 0.91))]
    lp.write_skill(pm.learn(recs), 0.02, 6000, recs)
    doc = json.loads((tmp_path / "learned" / "pipelines.json").read_text(encoding="utf-8"))
    assert doc["types"]["screen"]["pipeline"]["dedup"] == "medium" and doc["types"]["screen"]["videos"] == 2
    md = (tmp_path / "learned" / "pipelines.md").read_text(encoding="utf-8")
    assert "| screen | generic | medium | auto | on | off | 2,000 |" in md and "Recognise the type by" in md


# --- answer accuracy ------------------------------------------------------------------------------

def _ans(video, vtype, dedup, tokens, accuracy):
    cfg = {"persona": "generic", "dedup": dedup, "resize": "auto" if dedup != "dense" else "dense", "segment": True, "match": False}
    return {"video": video, "type": vtype, "config": cfg, "tokens": tokens, "native": 100000, "accuracy": accuracy}


def test_parse_model_json_and_scores():
    assert pm.parse_model_json('Sure!\n```json\n[{"q": "a", "a": "b"}]\n```') == [{"q": "a", "a": "b"}]
    assert pm.parse_model_json("nothing") is None
    assert pm.coerce_scores([1, 0.4, "x", 0.9], 5) == [1.0, 0.5, 0.0, 1.0, 0.0]
    assert pm.coerce_scores({"scores": [1, 0]}, 2) == [1.0, 0.0]


def test_choose_measured_ignores_the_dense_ceiling_and_takes_the_cheapest_close_one():
    recs = [_ans(v, "screen", d, t, a) for v in ("a", "b") for d, t, a in
            (("dense", 0, 1.0), ("default", 5000, 0.80), ("light", 3000, 0.78), ("strict", 600, 0.40))]
    table = pm.accuracy_table(recs)["screen"]
    best = pm.choose_measured(table, tolerance=0.05)
    assert best["config"]["dedup"] == "light" and best["accuracy"] == 0.78
    assert pm.choose_measured({k: v for k, v in table.items() if "dense" in k}) is None


def test_proxy_agreement_needs_enough_runs():
    answers = [_ans("a", "x", d, 1, acc) for d, acc in (("default", 0.9), ("light", 0.6), ("medium", 0.3), ("strict", 0.0))]
    records = [{"video": "a", "config": a["config"], "quality": a["accuracy"] * 0.5 + 0.1} for a in answers]
    r, n = pm.proxy_agreement(answers, records)
    assert n == 4 and r > 0.99
    assert pm.proxy_agreement(answers[:2], records) == (None, 2)


def test_learned_skill_prefers_measured_accuracy(tmp_path, monkeypatch):
    monkeypatch.setattr(lp, "LEARNED", tmp_path / "learned")
    recs = [_rec(v, "screen", d, "auto", t, q) for v in ("a", "b") for d, t, q in (("default", 5000, 0.9), ("strict", 500, 0.95))]
    answers = [_ans(v, "screen", d, t, a) for v in ("a", "b") for d, t, a in (("dense", 0, 1.0), ("default", 5000, 0.8), ("strict", 500, 0.2))]
    learned = pm.learn(recs, answers=answers)
    assert learned["screen"]["best"]["config"]["dedup"] == "strict"           # the coverage score says strict is fine
    lp.write_skill(learned, 0.02, 6000, recs)
    doc = json.loads((tmp_path / "learned" / "pipelines.json").read_text(encoding="utf-8"))["types"]["screen"]
    assert doc["basis"] == "answers" and doc["pipeline"]["dedup"] == "default" and doc["accuracy"] == 0.8 and doc["ceiling"] == 1.0
    assert "answers right" in (tmp_path / "learned" / "pipelines.md").read_text(encoding="utf-8")


def test_check_answers_frame_staging_and_claude_wrapper(tmp_path, monkeypatch):
    import check_answers as ca
    src = tmp_path / "x.jpg"
    src.write_bytes(b"jpg")
    listing = ca.stage_frames([{"t": 75.0, "path": str(src)}, {"t": 5.0, "path": str(src)}], tmp_path / "out")
    assert listing == ["f01_t0005.jpg (at 00:05)", "f02_t0075.jpg (at 01:15)"] and (tmp_path / "out" / "f02_t0075.jpg").exists()

    calls = []

    class R:
        returncode, stderr = 0, ""
        stdout = json.dumps({"result": '["blue", "two"]', "total_cost_usd": 0.05})

    monkeypatch.setattr(ca.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or R())
    monkeypatch.setattr(ca.shutil, "which", lambda name: "claude")
    spend = ca.Spend(1.0)
    qs = [{"q": "colour?", "a": "blue"}, {"q": "how many?", "a": "2"}]
    assert ca.answer_questions(listing, qs, tmp_path, "m", spend) == ["blue", "two"]
    assert "--tools" in calls[0] and "Read" in calls[0] and "--no-session-persistence" in calls[0]
    ca.judge(qs, ["blue", "two"], tmp_path, "m", spend)
    assert calls[1][calls[1].index("--tools") + 1] == ""                      # the judge has no tools
    assert spend.calls == 2 and abs(spend.total - 0.10) < 1e-9 and not spend.over
