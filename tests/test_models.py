import hashlib
import http.server
import threading

import numpy as np
import pytest

from blocks import models


def test_preprocess_shapes(tmp_path):
    from PIL import Image
    p = tmp_path / "a.jpg"
    Image.new("RGB", (320, 180), (200, 10, 10)).save(p)
    fast = models.preprocess(str(p), {"input": 224, "norm": "imagenet"})
    sig = models.preprocess(str(p), {"input": 224, "norm": "half"})
    mob = models.preprocess(str(p), {"input": 256, "norm": "none"})
    assert fast.shape == (3, 224, 224) and fast.dtype == np.float32
    assert sig.shape == (3, 224, 224) and sig.dtype == np.float16 and -1.01 <= float(sig.min()) and float(sig.max()) <= 1.01
    assert mob.shape == (3, 256, 256) and mob.dtype == np.float16
    assert float(fast[:, 0, :].max()) < -1.5                       # letterbox padding is zero pixels, normalised
    assert np.array_equal(fast, models.preprocess(str(p), {"input": 224, "norm": "imagenet"}))


def test_l2norm():
    x = models.l2norm(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert abs(np.linalg.norm(x[0]) - 1) < 1e-6 and np.isfinite(x).all()


@pytest.fixture
def server(tmp_path_factory):
    root = tmp_path_factory.mktemp("srv")
    data = bytes(range(256)) * 4096
    (root / "mnv3s_fast.onnx").write_bytes(data)

    class H(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *a):
            pass

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                start = int(rng[6:].split("-")[0])
                self.send_response(206)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                self.wfile.write(data[start:])
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/", data
    srv.shutdown()


def test_fetch_verify_resume_idempotent(server, tmp_path, monkeypatch):
    url, data = server
    good = hashlib.sha256(data).hexdigest()
    m = models.manifest()
    m["fast"]["files"]["model"]["sha256"] = good
    monkeypatch.setattr(models, "manifest", lambda: m)
    d = tmp_path / "models"
    d.mkdir()
    (d / "mnv3s_fast.onnx.part").write_bytes(data[:5000])         # resume path
    models.fetch("fast", d, base_url=url)
    assert (d / "mnv3s_fast.onnx").read_bytes() == data and models.is_verified("fast", d)
    models.fetch("fast", d, base_url="http://127.0.0.1:9/")        # no network needed the second time
    m["fast"]["files"]["model"]["sha256"] = "0" * 64                # checksum mismatch path
    d2 = tmp_path / "m2"
    with pytest.raises(SystemExit, match="checksum mismatch"):
        models.fetch("fast", d2, base_url=url)
    assert not (d2 / "mnv3s_fast.onnx.part").exists()


def test_unpublished_checksum_and_license_gate(tmp_path, monkeypatch):
    m = models.manifest()
    m["fast"]["files"]["model"]["sha256"] = ""
    monkeypatch.setattr(models, "manifest", lambda: m)
    with pytest.raises(SystemExit, match="not published"):
        models.fetch("fast", tmp_path)
    with pytest.raises(SystemExit, match="accept-license"):
        models.fetch("mobileclip2-s2", tmp_path, accepted={})


def test_load_returns_none_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("VIDEO_SENSE_MODEL_DIR", str(tmp_path))
    models.load.cache_clear()
    assert models.load("fast") is None
