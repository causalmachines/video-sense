"""Sidecar / embedded subtitles and SRT + VTT parsing."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

TEXT_CODECS = {"subrip", "srt", "mov_text", "webvtt", "ass", "ssa", "text"}
_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
_ARROW = re.compile(r"(\S+)\s*-->\s*(\S+)")
_TAG = re.compile(r"<[^>]+>")


def _sec(stamp: str) -> float | None:
    m = _TS.fullmatch(stamp.strip())
    if not m:
        return None
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _parse_cues(text: str) -> list[dict]:
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        for i, ln in enumerate(lines):
            m = _ARROW.search(ln)
            if m:
                a, b = _sec(m.group(1)), _sec(m.group(2))
                body = " ".join(_TAG.sub("", x).strip() for x in lines[i + 1:]).strip()
                if a is not None and b is not None and body:
                    out.append({"start": a, "end": b, "text": body})
                break
    return out


def unroll(segments: list[dict]) -> list[dict]:
    """Collapse rolling captions (YouTube auto-captions repeat each line two or three times)."""
    out: list[dict] = []
    last, end = "", -1.0
    for s in segments:
        text = s["text"]
        if s["start"] - end <= 0.1:                 # only touching cues; a later repeat is real speech
            if text == last:
                end = s["end"]
                continue
            if last and text.startswith(last + " "):
                text = text[len(last):].strip()
        out.append({**s, "text": text})
        last, end = text, s["end"]
    return out


def parse_srt(text: str) -> list[dict]:
    return _parse_cues(text.lstrip("﻿"))


def parse_vtt(text: str) -> list[dict]:
    return _parse_cues(re.sub(r"^﻿?WEBVTT[^\n]*\n", "", text.lstrip("﻿")))


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8-sig", errors="replace")


def find_sidecar(path: Path) -> Path | None:
    cands = []
    for ext in ("vtt", "srt"):
        cands += [p for p in path.parent.glob(f"{glob_escape(path.stem)}.{ext}")]
        cands += sorted(path.parent.glob(f"{glob_escape(path.stem)}.*.{ext}"))
    if not cands:
        return None
    def rank(p: Path):
        parts = p.name[len(path.stem) + 1:].split(".")
        lang = parts[0] if len(parts) == 2 else ""
        return (0 if lang == "" else 1 if lang.startswith("en") else 2, p.name)
    return sorted(cands, key=rank)[0]


def glob_escape(s: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", s)


def load_sidecar(path: Path) -> list[dict] | None:
    sc = find_sidecar(path)
    if sc is None:
        return None
    try:
        text = _read(sc)
    except OSError:
        return None
    segs = parse_vtt(text) if sc.suffix.lower() == ".vtt" else parse_srt(text)
    return segs or None


def extract_embedded(path: Path, streams: list[dict] | None = None) -> list[dict] | None:
    if streams is None:
        from .probe import subtitle_streams
        streams = subtitle_streams(path)
    text_idx = [i for i, s in enumerate(streams) if s.get("codec_name") in TEXT_CODECS]
    if not text_idx:
        return None
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", f"0:s:{text_idx[0]}", "-f", "webvtt", "-"],
                       capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        return None
    return parse_vtt(r.stdout) or None
