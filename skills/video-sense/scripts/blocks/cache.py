"""Index build + cache (§5.5, §5 Step 9). Atomic writes; validity by params hash and model shas."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import embed_fast as ef
from . import embed_sem as es
from . import models, params as P, personas, probe as pr, subs
from .candidates import build_candidates
from .segment import segment
from .types import Cand, Event, VSExit

SCHEMA = 1


def cache_root() -> Path:
    return Path(os.environ.get("VIDEO_SENSE_CACHE", Path.home() / ".cache" / "video-sense"))


@dataclass
class Index:
    meta: dict
    cands: list[Cand]
    fast: np.ndarray | None
    events: list[Event]
    sem: np.ndarray | None
    sem_rows: list[int]
    sharp: np.ndarray
    transcript: list[dict]
    transcript_status: str
    dir: Path
    cached: bool = False
    build_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.meta["duration"]

    def thumb(self, i: int) -> str:
        return str(self.dir / self.cands[i].thumb)


# --- keys -------------------------------------------------------------------------

def make_key(path: Path) -> str:
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        if size > (1 << 20):
            f.seek(max(0, size - (1 << 20)))
            h.update(f.read(1 << 20))
    return h.hexdigest()[:16]


def url_key(extractor: str, vid: str) -> str:
    return hashlib.sha1(f"url:{extractor}:{vid}".encode()).hexdigest()[:16]


def window_key(key: str, start: float | None, end: float | None) -> str:
    if start is None and end is None:
        return key
    return hashlib.sha1(f"{key}:{start or 0}-{end or 0}".encode()).hexdigest()[:16]


# --- load ---------------------------------------------------------------------------

def _wanted_models(sem_model: str) -> dict:
    return {"fast": models.model_sha("fast"), "sem": {sem_model: models.model_sha(sem_model)}}


def try_load(final: Path, sem_model: str) -> Index | None:
    try:
        if not (final / ".complete").exists():
            return None
        meta = json.loads((final / "meta.json").read_text(encoding="utf-8"))
        if meta.get("schema") != SCHEMA or meta.get("params_hash") != P.params_hash():
            return None
        if meta["models"]["fast"] != models.model_sha("fast"):
            return None
        raw = json.loads((final / "cands.json").read_text(encoding="utf-8"))
        cands = [Cand(i=c["i"], t=c["t"], thumb=c["thumb"], src=c["src"], event=c.get("event", -1)) for c in raw]
        fast = np.load(final / "fast.npy").astype(np.float32) if (final / "fast.npy").exists() else None
        events = [Event(id=e["id"], start=e["start"], end=e["end"], cands=e["cands"], reps=e["reps"], link=e.get("link", -1))
                  for e in json.loads((final / "events.json").read_text(encoding="utf-8"))]
        sem, rows = None, []
        sp = final / f"sem_{sem_model}.npy"
        if sp.exists() and meta["models"]["sem"].get(sem_model) == models.model_sha(sem_model):
            sem = np.load(sp).astype(np.float32)
            rows = json.loads((final / f"sem_{sem_model}_rows.json").read_text(encoding="utf-8"))
        tr = json.loads((final / "transcript.json").read_text(encoding="utf-8"))
        sharp = np.load(final / "sharp.npy")
        return Index(meta, cands, fast, events, sem, rows, sharp, tr.get("segments", []), tr.get("status", "failed"), final, cached=True)
    except (OSError, ValueError, KeyError):
        return None


# --- transcript -----------------------------------------------------------------------

def get_transcript(path: Path, info: dict, cfg: dict, mode: str, audio_dir: Path, url_ctx: dict | None = None) -> dict:
    """Return {"status", "source", "segments"} following §5.11 source order."""
    out = {"status": "no_captions", "source": None, "segments": []}
    if mode == "off":
        return {**out, "status": "disabled"}
    if url_ctx and url_ctx.get("subtitle_path"):
        try:
            from transcribe import parse_vtt
            segs = parse_vtt(url_ctx["subtitle_path"])
            if segs:
                return {"status": "ok", "source": "platform", "segments": _clean(segs)}
        except Exception:  # noqa: BLE001
            pass
    if not url_ctx:
        segs = subs.load_sidecar(path)
        if segs:
            return {"status": "ok", "source": "sidecar", "segments": segs}
        try:
            segs = subs.extract_embedded(path)
        except OSError:
            segs = None
        if segs:
            return {"status": "ok", "source": "embedded", "segments": segs}
    if not info.get("has_audio"):
        return {**out, "status": "no_audio"}
    backend = mode if mode in ("whisperx", "groq", "openai") else cfg.get("whisper_backend", "none")
    if mode == "auto":
        backend = None if cfg.get("whisper_backend") in ("auto", None) else cfg["whisper_backend"]
        from config import load_api_key
        if backend is None:
            b, k = load_api_key()
            backend = b if k else None
    if backend in (None, "none"):
        return out
    try:
        from whisper import transcribe_video
        audio_dir.mkdir(parents=True, exist_ok=True)
        segs, used = transcribe_video(str(path), audio_dir / "audio.mp3", backend=backend)
        segs = _clean(segs)
        return {"status": "ok" if segs else "no_speech", "source": used, "segments": segs}
    except SystemExit as e:
        models._log(f"transcription failed: {e}")
        return {**out, "status": "failed"}
    except Exception as e:  # noqa: BLE001
        models._log(f"transcription failed: {type(e).__name__}")
        return {**out, "status": "failed"}


def _clean(segs) -> list[dict]:
    return [{"start": float(s["start"]), "end": float(s["end"]), "text": str(s["text"])} for s in segs]


# --- build ---------------------------------------------------------------------------

class _Lap:
    """Per-stage timing on stderr (also feeds eval/perf.md)."""

    def __init__(self):
        self.t = time.time()

    def __call__(self, stage: str) -> None:
        now = time.time()
        models._log(f"{stage}: {now - self.t:.1f} s")
        self.t = now


def _write_sem(d: Path, idx_cands: list[Cand], events: list[Event], sem_model: str) -> tuple[np.ndarray | None, list[int]]:
    rows = sorted({r for e in events for r in e.reps})
    thumbs = [str(d / idx_cands[r].thumb) for r in rows]
    emb = es.embed_images(thumbs, sem_model)
    if emb is None:
        return None, []
    tmp = d / f"sem_{sem_model}.tmp.npy"
    np.save(tmp, emb.astype(np.float16))
    os.replace(tmp, d / f"sem_{sem_model}.npy")
    (d / f"sem_{sem_model}_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    return emb, rows


def build(media: Path, final: Path, key: str, cfg: dict, args, sem_model: str, source_label: str,
          url_ctx: dict | None = None) -> Index:
    t0 = time.time()
    tmp = final.parent / f"{final.name}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    notes: list[str] = []
    try:
        info = pr.probe(media)
        lap = _Lap()
        start = getattr(args, "start", None) or 0.0
        end = getattr(args, "end", None)
        persona = getattr(args, "effective_persona", None) or personas.get(getattr(args, "persona", None))
        extra = {"persona": persona} if persona.index_signature else {}
        cands, sharp = build_candidates(media, tmp, info, start, end, cfg["accelerator"] != "cpu",
                                        getattr(args, "max_candidates", P.MAX_CANDS), **extra)
        lap("candidates")
        thumbs = [str(tmp / c.thumb) for c in cands]
        fast = ef.embed_fast(thumbs) if persona.segment else None
        lap("fast embed")
        if fast is None and persona.segment:
            notes.append("events approximated")
        events = segment(cands, fast, sharp, info["duration"] if end is None else end,
                         P.DENSE_FPS if persona.sharpest_per_s else persona.fps)
        lap("segment")
        match = getattr(args, "match", True)
        sem, rows = _write_sem(tmp, cands, events, sem_model) if match else (None, [])
        lap("semantic embed")
        if sem is None and match:
            notes.append("no visual relevance")
        tr = get_transcript(media, info, cfg, getattr(args, "transcript", None) or cfg["transcript"], tmp / "audio", url_ctx)
        shutil.rmtree(tmp / "audio", ignore_errors=True)
        lap("transcript")
        np.save(tmp / "sharp.npy", sharp)
        if fast is not None:
            np.save(tmp / "fast.npy", fast.astype(np.float16))
        (tmp / "cands.json").write_text(json.dumps([{"i": c.i, "t": c.t, "src": c.src, "thumb": c.thumb, "event": c.event} for c in cands]), encoding="utf-8")
        (tmp / "events.json").write_text(json.dumps([{"id": e.id, "start": e.start, "end": e.end, "cands": e.cands, "reps": e.reps, "link": e.link} for e in events]), encoding="utf-8")
        (tmp / "transcript.json").write_text(json.dumps({"status": tr["status"], "source": tr["source"], "segments": tr["segments"]}), encoding="utf-8")
        meta = {"schema": SCHEMA, "key": key, "source": source_label, "duration": info["duration"], "width": info["width"],
                "height": info["height"], "fps": info["fps"], "has_audio": info["has_audio"], "created": time.time(),
                "models": {"fast": models.model_sha("fast"), "sem": {sem_model: models.model_sha(sem_model)} if sem is not None else {}},
                "params_hash": P.params_hash(), "transcript_source": tr["source"]}
        (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (tmp / ".complete").write_text("1")
        if final.exists():                       # concurrent builder won: discard ours
            shutil.rmtree(tmp, ignore_errors=True)
            idx = try_load(final, sem_model)
            if idx:
                return idx
            shutil.rmtree(final, ignore_errors=True)
            tmp.mkdir(parents=True, exist_ok=True)
            raise RuntimeError("retry")
        os.replace(tmp, final)
    except RuntimeError:
        return build(media, final, key, cfg, args, sem_model, source_label, url_ctx)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    idx = try_load(final, sem_model)
    if idx is None:
        raise VSExit(4, "index build produced an unreadable index")
    idx.cached, idx.build_s, idx.notes = False, round(time.time() - t0, 1), notes
    return idx


def add_semantic(idx: Index, sem_model: str) -> None:
    """Compute only sem_<model>* for an existing index (model switch)."""
    sem, rows = _write_sem(idx.dir, idx.cands, idx.events, sem_model)
    if sem is None:
        return
    meta = idx.meta
    meta["models"]["sem"][sem_model] = models.model_sha(sem_model)
    tmp = idx.dir / "meta.tmp"
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp, idx.dir / "meta.json")
    idx.sem, idx.sem_rows = sem.astype(np.float16).astype(np.float32), rows


def touch(idx: Index, source_label: str) -> None:
    try:
        idx.meta["source"] = source_label
        (idx.dir / "meta.json").write_text(json.dumps(idx.meta), encoding="utf-8")
    except OSError:
        pass


def load_or_build(media: Path, key: str, cfg: dict, args, sem_model: str, source_label: str,
                  url_ctx: dict | None = None) -> Index:
    root = cache_root() / "index"
    root.mkdir(parents=True, exist_ok=True)
    final = root / key
    idx = None if getattr(args, "no_cache", False) else try_load(final, sem_model)
    if idx is None and final.exists() and not getattr(args, "no_cache", False):
        # same index, but missing semantic file for this model? (try_load returns sem=None, still valid)
        pass
    if getattr(args, "no_cache", False) and final.exists():
        shutil.rmtree(final, ignore_errors=True)
    if idx:
        if idx.sem is None and getattr(args, "match", True) and models.load(sem_model) is not None:
            add_semantic(idx, sem_model)
        touch(idx, source_label)
        return idx
    return build(media, final, key, cfg, args, sem_model, source_label, url_ctx)


def persona_key(key: str, persona) -> str:
    """Personas that sample differently need their own index."""
    sig = persona.index_signature
    return hashlib.sha1(f"{key}:{sig}".encode()).hexdigest()[:16] if sig else key


def cleanup(cfg: dict) -> None:
    root = cache_root()
    stamp = root / ".last_cleanup"
    try:
        if stamp.exists() and time.time() - stamp.stat().st_mtime < 3600:
            return
        root.mkdir(parents=True, exist_ok=True)
        stamp.write_text(str(time.time()))
    except OSError:
        return
    now = time.time()
    idx_root = root / "index"
    if not idx_root.is_dir():
        return
    for d in idx_root.iterdir():
        try:
            if ".tmp-" in d.name:
                if now - d.stat().st_mtime > 3600:
                    shutil.rmtree(d, ignore_errors=True)
                continue
            mt = (d / "meta.json").stat().st_mtime if (d / "meta.json").exists() else d.stat().st_mtime
            if now - mt > cfg["index_ttl_days"] * 86400:
                shutil.rmtree(d, ignore_errors=True)
                continue
            for m in d.glob("media.*"):
                if now - m.stat().st_mtime > cfg["keep_media_days"] * 86400:
                    m.unlink(missing_ok=True)
        except OSError:
            continue
