from blocks.subs import find_sidecar, load_sidecar, parse_srt, parse_vtt


def test_srt_multiline_and_timestamps():
    segs = parse_srt("1\n00:00:12,000 --> 00:00:14,500\nthe <i>deadline</i>\nis near\n\n2\n01:00:00,5 --> 01:00:02,000\nx\n")
    assert segs[0] == {"start": 12.0, "end": 14.5, "text": "the deadline is near"}
    assert segs[1]["start"] == 3600.5


def test_vtt_short_and_long_timestamps():
    segs = parse_vtt("WEBVTT\n\nNOTE c\n\n00:12.000 --> 00:14.000 align:start\nhello\n\ncue1\n01:00:00.000 --> 01:00:01.000\nworld\n")
    assert [s["text"] for s in segs] == ["hello", "world"]
    assert segs[0]["start"] == 12.0 and segs[1]["start"] == 3600.0


def test_sidecar_preference(tmp_path):
    v = tmp_path / "clip [1].mp4"
    v.write_bytes(b"x")
    (tmp_path / "clip [1].fr.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nbonjour\n")
    (tmp_path / "clip [1].en.vtt").write_text("WEBVTT\n\n00:01.000 --> 00:02.000\nhello\n")
    assert find_sidecar(v).name == "clip [1].en.vtt"
    assert load_sidecar(v)[0]["text"] == "hello"
    assert find_sidecar(tmp_path / "other.mp4") is None


def test_unroll_rolling_captions():
    from blocks.subs import unroll
    texts = ["open settings", "open settings", "open settings then gaming", "then gaming", "then gaming and save"]
    segs = [{"start": float(i), "end": float(i + 1), "text": t} for i, t in enumerate(texts)]
    assert [s["text"] for s in unroll(segs)] == ["open settings", "then gaming", "and save"]
    apart = [{"start": 0.0, "end": 1.0, "text": "yes"}, {"start": 9.0, "end": 10.0, "text": "yes"}]
    assert len(unroll(apart)) == 2
