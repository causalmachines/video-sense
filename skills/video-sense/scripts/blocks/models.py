"""Model manifest, download (resume + sha256) and ONNX loading (§5 Step 4)."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

MANIFEST = Path(__file__).resolve().parent.parent / "models.json"
PROVIDERS = {"coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
             "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
             "cpu": ["CPUExecutionProvider"]}
_warned: set[str] = set()


def _log(msg: str) -> None:
    print(f"[video-sense] {msg}", file=sys.stderr)


def manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def model_dir() -> Path:
    from config import get_config
    return Path(get_config()["model_dir"])


def files_of(name: str) -> dict:
    return manifest()[name]["files"]


def is_verified(name: str, directory: Path | None = None) -> bool:
    d = directory or model_dir()
    for f in files_of(name).values():
        v = d / (f["name"] + ".verified")
        if not (d / f["name"]).exists() or not v.exists() or not f["sha256"] or v.read_text().strip() != f["sha256"]:
            return False
    return True


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, part: Path, label: str) -> None:
    for attempt, wait in enumerate((0, 2, 4, 8)):
        if wait:
            time.sleep(wait)
        try:
            have = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=30) as r:
                if have and r.status != 206:
                    have = 0
                total = have + int(r.headers.get("Content-Length") or 0)
                last = -1
                with open(part, "ab" if have else "wb") as out:
                    while chunk := r.read(1 << 20):
                        out.write(chunk)
                        have += len(chunk)
                        pct = int(have * 20 / total) if total else 0
                        if pct != last:
                            last = pct
                            _log(f"downloading {label} {have >> 20}/{total >> 20} MB")
            return
        except urllib.error.HTTPError as e:
            if e.code == 416:       # already complete
                return
            if attempt == 3:
                raise
        except OSError:
            if attempt == 3:
                raise


def fetch(name: str, directory: Path | None = None, accepted: dict | None = None, base_url: str | None = None) -> None:
    m = manifest()
    spec = m[name]
    if spec.get("requires_acceptance"):
        if accepted is None:
            from config import get_config
            accepted = get_config()["accepted"]
        if not accepted.get(name):
            raise SystemExit(f"{name} is research-licensed ({spec['license']}); run setup.py --accept-license {name} first.")
    d = directory or model_dir()
    d.mkdir(parents=True, exist_ok=True)
    base = base_url or m["base_url"]
    for f in spec["files"].values():
        target, marker = d / f["name"], d / (f["name"] + ".verified")
        want = f["sha256"]
        if not want:
            raise SystemExit(f"model checksum not published yet for {f['name']} (maintainer: run tools/export_models.py)")
        if target.exists() and marker.exists() and marker.read_text().strip() == want:
            continue
        part = d / (f["name"] + ".part")
        _download(base + f["name"], part, f["name"])
        if sha256_file(part) != want:
            part.unlink(missing_ok=True)
            raise SystemExit(f"model checksum mismatch: {f['name']}")
        os.replace(part, target)
        marker.write_text(want)


def import_dir(name: str, src: Path, directory: Path | None = None) -> None:
    """Offline install: copy a model's files from a local directory (e.g. a fresh export), verifying sha256."""
    import shutil
    d = directory or model_dir()
    d.mkdir(parents=True, exist_ok=True)
    for f in files_of(name).values():
        s = Path(src) / f["name"]
        if not s.exists():
            raise SystemExit(f"{s} not found")
        if not f["sha256"] or sha256_file(s) != f["sha256"]:
            raise SystemExit(f"model checksum mismatch: {f['name']}")
        shutil.copyfile(s, d / (f["name"] + ".part"))
        os.replace(d / (f["name"] + ".part"), d / f["name"])
        (d / (f["name"] + ".verified")).write_text(f["sha256"])


# --- loading -------------------------------------------------------------------

class Loaded:
    """Sessions are created lazily: a cached run only needs the text tower, an index build only the vision tower."""

    def __init__(self, name: str, spec: dict, paths: dict, accelerator: str, tok=None):
        self.name, self.spec, self.paths, self.accelerator, self.tok = name, spec, paths, accelerator, tok
        self._sessions: dict = {}

    def session(self, key: str):
        if key not in self._sessions:
            self._sessions[key] = _session(self.paths[key], self.accelerator)
        return self._sessions[key]


def preload_cuda(ort) -> None:
    """Load the CUDA and cuDNN libraries installed by pip, which are not on the system path."""
    if os.name == "nt":
        # cuDNN loads its sub-libraries by name while running, so their folders must be on PATH
        found = [str(d) for d in Path(ort.__file__).parent.parent.glob("nvidia/*/bin")]
        path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join([*(d for d in found if d not in path), path])
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()


def _session(path: Path, accelerator: str):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = min(8, os.cpu_count() or 1)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if accelerator == "cuda":
        preload_cuda(ort)
    avail = set(ort.get_available_providers())
    provs = [p for p in PROVIDERS[accelerator] if p in avail] or ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), so, providers=provs)


@functools.lru_cache(maxsize=None)
def load(name: str) -> Loaded | None:
    """Return a loaded model or None on any failure (callers apply §5.9)."""
    try:
        from config import get_config
        cfg = get_config()
        d = Path(cfg["model_dir"])
        if not is_verified(name, d):
            raise FileNotFoundError(f"model {name} not installed")
        spec = manifest()[name]
        paths = {k: d / f["name"] for k, f in spec["files"].items() if k != "tok"}
        tok = None
        if "tok" in spec["files"]:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(d / spec["files"]["tok"]["name"]))
        return Loaded(name, spec, paths, cfg["accelerator"], tok)
    except Exception as e:  # noqa: BLE001 - fail open (G-1)
        if name not in _warned:
            _warned.add(name)
            _log(f"model {name} unavailable: {type(e).__name__}: {e}")
        return None


def model_sha(name: str) -> str:
    return "|".join(f["sha256"] for f in files_of(name).values())


# --- preprocessing (exact per spec) -----------------------------------------------

def preprocess(path: str, spec: dict) -> np.ndarray:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    n, norm = spec["input"], spec["norm"]
    if norm == "imagenet":                       # letterbox, pad colour 0, bilinear
        w, h = im.size
        s = n / max(w, h)
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        canvas = Image.new("RGB", (n, n), (0, 0, 0))
        canvas.paste(im, ((n - im.size[0]) // 2, (n - im.size[1]) // 2))
        a = np.asarray(canvas, dtype=np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        return a.transpose(2, 0, 1).astype(np.float32)
    if norm == "half":                           # squash, bicubic, mean .5 std .5
        im = im.resize((n, n), Image.BICUBIC)
        a = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
        return a.transpose(2, 0, 1).astype(np.float16)
    w, h = im.size                               # "none": short side n, centre crop
    s = n / min(w, h)
    im = im.resize((max(n, round(w * s)), max(n, round(h * s))), Image.BICUBIC)
    l, t = (im.size[0] - n) // 2, (im.size[1] - n) // 2
    im = im.crop((l, t, l + n, t + n))
    return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1).astype(np.float16)


def l2norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def embed_images_with(model: Loaded, key: str, paths: list[str], batch: int = 32) -> np.ndarray:
    sess = model.session(key)
    inp = sess.get_inputs()[0].name
    out = []
    for i in range(0, len(paths), batch):
        x = np.stack([preprocess(p, model.spec) for p in paths[i:i + batch]])
        out.append(np.asarray(sess.run(None, {inp: x})[0]).reshape(len(x), -1))
    return l2norm(np.concatenate(out)) if out else np.zeros((0, model.spec["dim"]), np.float32)


def embed_texts_with(model: Loaded, texts: list[str]) -> np.ndarray:
    ctx = model.spec["ctx"]
    pad_id = int(model.spec.get("pad_id", 0))
    model.tok.enable_padding(length=ctx, pad_id=pad_id, pad_token=model.tok.id_to_token(pad_id) or "[PAD]")
    model.tok.enable_truncation(ctx)
    ids = np.asarray([e.ids for e in model.tok.encode_batch(texts)], dtype=np.int64)   # normalisation lives in tokenizer.json
    sess = model.session("text")
    out = sess.run(None, {sess.get_inputs()[0].name: ids})[0]
    return l2norm(np.asarray(out).reshape(len(texts), -1))
