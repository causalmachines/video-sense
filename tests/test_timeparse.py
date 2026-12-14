import pytest

from blocks.timeparse import find_range, parse_time


@pytest.mark.parametrize("s,v", [("90", 90), ("1:30", 90), ("00:01:30", 90), ("1m30s", 90), ("45s", 45), ("2m", 120)])
def test_parse_time(s, v):
    assert parse_time(s) == v


def test_parse_time_bad():
    with pytest.raises(ValueError):
        parse_time("soon")


@pytest.mark.parametrize("q,dur,exp", [
    ("what happens at 3:20", None, (195, 205)), ("around 3:20", None, (195, 205)),
    ("between 2:00 and 3:00", None, (120, 180)), ("from 2:00 to 3:00", None, (120, 180)),
    ("the first 30 seconds", None, (0, 30)), ("first 2 minutes", None, (0, 120)),
    ("the last 30 seconds", 100, (70, 100)), ("last minute", 300, (240, 300)),
    ("at 45s", None, (40, 50)), ("at 1m30s", None, (85, 95)), ("at 01:02:03", None, (3718, 3728)),
    ("nothing here", None, None),
])
def test_find_range(q, dur, exp):
    assert find_range(q, dur) == exp
