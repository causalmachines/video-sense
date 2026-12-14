"""ffprobe wrapper."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .types import VSExit


def _ffprobe(args: list[str]) -> dict:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", *args], capture_output=True, encoding="utf-8", errors="replace")
    except OSError:
        raise VSExit(5, "ffprobe not found; run setup") from None
    try:
        return json.loads(r.stdout or "{}")
    except ValueError:
        return {}


def _fps(s: str) -> float:
    try:
        a, b = s.split("/")
        return float(a) / float(b) if float(b) else 0.0
    except (ValueError, AttributeError):
        return 0.0


def rotation_of(stream: dict) -> int:
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            return int(round(float(sd["rotation"]))) % 360
    try:
        return int(stream.get("tags", {}).get("rotate", 0)) % 360
    except (TypeError, ValueError):
        return 0


def parse_probe(data: dict, has_audio: bool) -> dict:
    streams = data.get("streams", [])
    if not streams:
        raise VSExit(4, "no video stream (audio-only file?)")
    s, fmt = streams[0], data.get("format", {})
    w, h = int(s.get("width", 0)), int(s.get("height", 0))
    if rotation_of(s) in (90, 270):
        w, h = h, w
    dur = 0.0
    for v in (s.get("duration"), fmt.get("duration")):
        try:
            dur = float(v)
        except (TypeError, ValueError):
            continue
        if dur > 0:
            break
    try:
        start = float(fmt.get("start_time", 0) or 0)
    except ValueError:
        start = 0.0
    return {"duration": dur, "width": w, "height": h, "fps": _fps(s.get("avg_frame_rate", "0/1")),
            "start_time": start, "has_audio": has_audio, "codec": s.get("codec_name", "")}


def probe(path: Path) -> dict:
    v = _ffprobe(["-select_streams", "v:0", "-show_entries",
                  "stream=width,height,avg_frame_rate,duration,codec_name:stream_side_data=rotation:stream_tags=rotate:format=duration,start_time",
                  "-of", "json", str(path)])
    a = _ffprobe(["-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "json", str(path)])
    info = parse_probe(v, bool(a.get("streams")))
    if info["duration"] <= 0:
        if path.stat().st_size > 0:
            raise VSExit(3, "file is not available locally (cloud placeholder?) — download it first")
        raise VSExit(4, "cannot determine duration")
    return info


def subtitle_streams(path: Path) -> list[dict]:
    d = _ffprobe(["-select_streams", "s", "-show_entries", "stream=index,codec_name", "-of", "json", str(path)])
    return d.get("streams", [])
