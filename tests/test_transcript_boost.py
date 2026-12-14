from blocks.transcript_boost import event_boost, seg_scores, words
from blocks.types import Event


def test_boost_picks_matching_event():
    tr = [{"start": 5, "end": 8, "text": "welcome to the talk"}, {"start": 72, "end": 75, "text": "now let us talk about recall and precision"}]
    sc = seg_scores(tr, "what is on the slide when she mentions recall?", [])
    events = [Event(0, 0, 40, [0], [0]), Event(1, 40, 90, [1], [1]), Event(2, 90, 120, [2], [2])]
    event_boost(events, tr, sc)
    assert max(events, key=lambda e: e.boost).id == 1 and events[2].boost == 0


def test_words_drop_stop_and_short():
    assert words("The cat is on a mat") == {"cat", "mat"}
