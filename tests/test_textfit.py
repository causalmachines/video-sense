from PIL import Image

from blocks import textfit
from blocks.budget import pick_tokens
from blocks.types import Pick

REF = ["ERROR 502: Payment gateway timeout", "Save changes"]


def reader(min_width):
    """Fake OCR: the text is only readable at min_width or wider."""
    return lambda im: list(REF) if im.width >= min_width else ["ERR0R"]


def test_recall_tolerates_small_ocr_slips():
    assert textfit.text_recall(REF, ["ERROR 502:Payment gatewav timeout", "Save changes"]) == 1.0
    assert textfit.text_recall(REF, ["Save changes"]) < textfit.TEXT_KEEP


def test_picks_the_smallest_size_that_keeps_text():
    im = Image.new("RGB", (1920, 1080))
    assert textfit.smallest_side(im, reader(700))[0] == 768
    assert textfit.smallest_side(im, reader(1100))[0] == 1280
    side, recall = textfit.smallest_side(im, reader(1900))     # nothing within the token cap is enough
    assert side == textfit.max_long_side(1920, 1080) and recall < textfit.TEXT_KEEP
    assert textfit.smallest_side(im, lambda im: []) is None


def test_trim_stays_spread_over_time():
    times = [0, 1, 2, 3, 50, 60, 70, 90]
    picks = [Pick(t=float(t), event=0, tier="M", role="primary", why="", score=9 if t < 4 else 1, width=1280) for t in times]
    kept = [p.t for p in textfit._trim(picks, 5 * pick_tokens(picks[0], 1920, 1080), 1920, 1080)]
    assert kept[0] == 0.0 and kept[-1] == 90.0 and {50.0, 70.0} <= set(kept)     # small late changes survive


def test_trim_keeps_first_and_last():
    picks = [Pick(t=float(i), event=0, tier="M", role="primary", why="", score=s, width=1280) for i, s in enumerate([0, 3, 1, 0])]
    cost = pick_tokens(picks[0], 1920, 1080)
    assert [p.t for p in textfit._trim(picks, 3 * cost, 1920, 1080)] == [0.0, 1.0, 3.0]  # equal holes: keep the bigger change


def test_missing_ocr_fails_open(monkeypatch):
    monkeypatch.setattr(textfit, "engine", lambda: None)
    picks = [Pick(t=0.0, event=0, tier="M", role="primary", why="")]
    kept, notes = textfit.fit(None, picks, 100, 1920, 1080)
    assert kept == picks and picks[0].width == 0 and "OCR not installed" in notes[0]
