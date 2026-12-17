from types import SimpleNamespace

from PIL import Image, ImageDraw

from blocks import cache, personas
from blocks.router import persona_name
from blocks.types import Cand


def _ctx(tmp_path, frames, duration, k_hint=20):
    """frames: (time, box or None) drawn on a grey 320x180 screen."""
    cands, thumbs = [], []
    for i, (t, box) in enumerate(frames):
        im = Image.new("RGB", (320, 180), (120, 120, 120))
        if box:
            ImageDraw.Draw(im).rectangle(box, fill=(250, 250, 250))
        p = tmp_path / f"{i}.png"
        im.save(p)
        cands.append(Cand(i, t, str(p), "dense", event=0))
        thumbs.append(str(p))
    return SimpleNamespace(cands=cands, duration=duration, k_hint=k_hint, notes=[]), thumbs


SMALL, BIG, HUGE = (16, 16, 47, 47), (0, 0, 160, 90), (0, 0, 319, 140)


def test_developer_shows_before_and_after_each_action(tmp_path):
    c, thumbs = _ctx(tmp_path, [(0.0, None), (5.0, SMALL), (5.2, BIG), (20.0, HUGE)], 30.0)
    picks = personas.repro_picks(c, thumbs, personas.get("developer"))
    assert [p.t for p in picks] == [0.0, 5.2, 20.0]               # two actions; the burst at 5 s is one
    assert [p.why for p in picks] == ["before action 1", "after action 1, before action 2", "final state, after action 2"]
    assert picks[-1].tier == "L"


def test_pointer_movement_is_not_an_action(tmp_path):
    pointer_a, pointer_b, checkbox = (40, 40, 42, 44), (200, 100, 202, 104), (100, 60, 107, 67)   # 320 px wide screen
    c, thumbs = _ctx(tmp_path, [(0.0, pointer_a), (5.0, pointer_b), (9.0, checkbox)], 12.0)
    assert personas.only_pointer_moved(thumbs[0], thumbs[1])
    assert not personas.only_pointer_moved(thumbs[0], thumbs[2])


def test_only_pointer_movement_gives_one_frame(tmp_path):
    c, thumbs = _ctx(tmp_path, [(0.0, (40, 40, 42, 44)), (5.0, (200, 100, 202, 104))], 10.0)
    assert len(personas.repro_picks(c, thumbs, personas.get("developer"))) == 1


def test_student_takes_each_slide_when_most_complete(tmp_path):
    c, thumbs = _ctx(tmp_path, [(0.0, None), (10.0, SMALL), (40.0, HUGE)], 60.0)
    picks = personas.slide_picks(c, thumbs, personas.get("student"))
    assert [p.t for p in picks] == [10.0, 40.0]                    # the small addition is the same slide


def test_student_separates_slides_with_small_titles(tmp_path):
    title_a, title_b = (16, 16, 111, 47), (16, 16, 175, 47)          # a small share of the screen
    c, thumbs = _ctx(tmp_path, [(0.0, title_a), (40.0, (16, 64, 111, 95)), (90.0, title_b)], 120.0)
    assert [p.t for p in personas.slide_picks(c, thumbs, personas.get("student"))] == [0.0, 40.0, 90.0]


def test_surveillance_finds_every_episode(tmp_path):
    frames = [(0.0, None), (20.0, BIG), (22.0, None), (50.0, SMALL), (51.0, None)]
    c, thumbs = _ctx(tmp_path, frames, 100.0)
    picks = personas.motion_picks(c, thumbs, personas.get("surveillance"))
    assert sorted({p.t for p in picks}) == [20.0, 50.0]


def test_surveillance_reports_no_activity(tmp_path):
    c, thumbs = _ctx(tmp_path, [(0.0, None)], 100.0)
    picks = personas.motion_picks(c, thumbs, personas.get("surveillance"))
    assert picks and all(p.role == "coverage" for p in picks) and "no activity" in c.notes[0]


def test_persona_choice_and_index_keys():
    args = SimpleNamespace(persona=None, plan='{"intent":"steps","persona":"developer"}')
    assert persona_name(args) == "developer"
    args.persona = "student"
    assert persona_name(args) == "student"
    assert persona_name(SimpleNamespace(persona=None, plan='{"persona":"nope"}')) == "generic"
    assert cache.persona_key("abc", personas.get("generic")) == "abc"
    keys = {cache.persona_key("abc", p) for p in personas.PERSONAS.values()}
    assert len(keys) == len(personas.PERSONAS)
