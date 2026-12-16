from PIL import Image, ImageDraw

from blocks.candidates import drop_redundant


def _frames(tmp_path, images):
    out = []
    for i, im in enumerate(images):
        p = tmp_path / f"{i}.png"
        im.save(p)
        out.append((float(i), str(p)))
    return out


def _solid(level, box=None):
    im = Image.new("RGB", (320, 180), (level, level, level))
    if box:
        ImageDraw.Draw(im).rectangle(box, fill=(200, 0, 0))
    return im


def test_identical_frames_are_dropped(tmp_path):
    assert [t for t, _ in drop_redundant(_frames(tmp_path, [_solid(100)] * 5))] == [0.0]


def test_small_local_change_is_kept(tmp_path):
    images = [_solid(100), _solid(100, box=(32, 32, 47, 47)), _solid(100, box=(32, 32, 47, 47))]
    assert [t for t, _ in drop_redundant(_frames(tmp_path, images))] == [0.0, 1.0]


def test_slow_fade_compares_with_last_kept(tmp_path):
    images = [_solid(100 + 3 * i) for i in range(10)]      # 3 levels per step, under the threshold of 8
    assert [t for t, _ in drop_redundant(_frames(tmp_path, images))] == [0.0, 3.0, 6.0, 9.0]
