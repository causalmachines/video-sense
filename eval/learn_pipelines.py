#!/usr/bin/env python3
"""Learn which pipeline blocks work for which kind of video.

For each video type (screen recording, lecture, cooking/vlog, door camera, head camera) it
  1. picks random YouTube videos for that type (60-240 s),
  2. runs video-sense with many block combinations: redundancy filter strength, event segmentation, SigLIP
     matching and image resizing (with OCR text checks for screen recordings),
  3. scores each run against the whole video: image tokens used, how well the kept frames cover the video, and
     how much on-screen text survives,
  4. keeps, per type, the cheapest combination whose quality is within a tolerance of the best, and writes it
     where the skill reads it: skills/video-sense/learned/pipelines.{json,md}.

Run it with the plugin's own Python so the models and OCR are importable:
    ~/.cache/video-sense/venv/Scripts/python.exe eval/learn_pipelines.py --per-type 2
Raw runs are appended to eval/results/pipelines.jsonl, so an interrupted run resumes and `--learn-only` relearns.
Accuracy here means what the frames still contain, not whether Claude answers a question correctly (no LLM judge).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "skills" / "video-sense" / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).parent))
import pipeline_metrics as pm  # noqa: E402

RESULTS = ROOT / "eval" / "results" / "pipelines.jsonl"
LEARNED = ROOT / "skills" / "video-sense" / "learned"
DEDUPS = ("off", "light", "medium", "strict")

TYPES = {
    "screen": {
        "persona": "developer",
        "recognise": "screen recording or software tutorial: a desktop, settings pages, an editor, a terminal, a browser",
        "queries": ["windows 11 settings fix tutorial", "excel tutorial for beginners screen recording", "vs code debugging python tutorial",
                    "how to fix error on windows screen recording", "chrome devtools tutorial", "git tutorial terminal for beginners"],
    },
    "lecture": {
        "persona": "student",
        "recognise": "lecture, talk, slides or a meeting: a speaker or slides that change now and then",
        "queries": ["university lecture professor explains", "ted talk short speaker on stage", "classroom lecture whiteboard teacher explains",
                    "conference talk speaker slides"],
    },
    "everyday": {
        "persona": "generic",
        "recognise": "produced footage with cuts: cooking, travel vlog, documentary, product demo",
        "queries": ["easy recipe how to make", "travel vlog short", "short documentary explained", "diy how to build step by step"],
    },
    "fixed-camera": {
        "persona": "surveillance",
        "recognise": "fixed camera that never moves: door camera, CCTV, dashcam parked, traffic camera",
        "queries": ["front door camera footage package", "cctv footage caught on camera", "security camera footage driveway", "traffic camera live footage"],
    },
    "head-camera": {
        "persona": "egocentric",
        "recognise": "handheld or head-worn footage of someone doing things: GoPro, first person, daily routine",
        "queries": ["gopro pov morning routine", "first person pov cooking", "pov day at the gym gopro", "egocentric daily life head camera"],
    },
}


def log(msg: str) -> None:
    print(f"[learn] {msg}", file=sys.stderr, flush=True)


# --- videos ----------------------------------------------------------------------------------

def search(query: str, n: int = 25) -> list[dict]:
    try:
        r = subprocess.run(["yt-dlp", "--no-warnings", "--encoding", "utf-8", "--flat-playlist", "--print",
                            "%(id)s\t%(duration)s\t%(live_status)s\t%(title)s", f"ytsearch{n}:{query}"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    except subprocess.TimeoutExpired:
        log(f"search timed out: {query}")
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        parts = line.split("\t", 3)
        if len(parts) == 4 and parts[1].replace(".", "").isdigit() and parts[2] in ("not_live", "NA", "was_live"):
            out.append({"id": parts[0], "duration": float(parts[1]), "title": parts[3]})
    return out


def pick_videos(vtype: str, count: int, rng: random.Random, taken: set[str], dmin: float, dmax: float) -> list[dict]:
    queries = list(TYPES[vtype]["queries"])
    rng.shuffle(queries)
    chosen: list[dict] = []
    for q in queries:
        pool = [v for v in search(q) if dmin <= v["duration"] <= dmax and v["id"] not in taken]
        rng.shuffle(pool)
        for v in pool[: count - len(chosen)]:
            chosen.append({**v, "type": vtype, "query": q})
            taken.add(v["id"])
        if len(chosen) >= count:
            break
    return chosen


def download(video: dict, work: Path) -> Path | None:
    for old in work.glob(f"{video['id']}.*"):
        if old.suffix not in (".part", ".ytdl"):
            return old
    try:
        subprocess.run(["yt-dlp", "--no-warnings", "-q", "--no-playlist", "-f", "bv*[height<=720]/b[height<=720]/bv*",
                        "-o", str(work / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={video['id']}"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    except subprocess.TimeoutExpired:
        log(f"download timed out: {video['id']}")
    return next((p for p in work.glob(f"{video['id']}.*") if p.suffix not in (".part", ".ytdl")), None)


# --- reference -------------------------------------------------------------------------------

def ffmpeg_frames(video: Path, out: Path, vf: str) -> list[Path]:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf, "-q:v", "3", str(out / "%05d.jpg")], check=True, timeout=900,
                   capture_output=True)
    return sorted(out.glob("*.jpg"))


class Reader:
    """OCR with a cache keyed by file content, so the same frame is read once however often it is delivered."""

    def __init__(self):
        from blocks import textfit
        self.engine = textfit.engine()
        self.cache: dict[str, set[str]] = {}

    def __bool__(self):
        return self.engine is not None

    def words(self, path: Path) -> set[str]:
        from PIL import Image
        key = hashlib.sha1(path.read_bytes()).hexdigest()
        if key not in self.cache:
            self.cache[key] = pm.words(self.engine(Image.open(path).convert("RGB")))
        return self.cache[key]


def build_reference(video: Path, scratch: Path, reader: Reader) -> dict:
    from blocks import embed_fast
    small = ffmpeg_frames(video, scratch / "ref", "fps=1,scale=640:-2")
    emb = embed_fast.embed_fast([str(p) for p in small])
    if emb is None:
        raise SystemExit("fast model not installed: run setup.py --install first")
    ref_words: set[str] = set()
    if reader:
        big = ffmpeg_frames(video, scratch / "refbig", "fps=1/3,scale='min(1280,iw)':-2")
        for p in big:
            ref_words |= reader.words(p)
    return {"emb": emb, "words": ref_words, "seconds": len(small)}


# --- configurations --------------------------------------------------------------------------

def configs_for(persona: str, ocr_ok: bool) -> list[dict]:
    def c(dedup, resize, segment, match):
        return {"persona": persona, "dedup": dedup, "resize": resize, "segment": segment, "match": match}
    grid = [c(d, "auto", s, m) for d in DEDUPS for s in (True, False) for m in (False, True)]
    grid.append(c("default", "auto", True, False))                       # what the persona does with no pipeline given
    grid += [c("medium", r, True, False) for r in ("small", "full") + (("text_safe",) if ocr_ok else ())]
    return grid


def run_config(video: Path, title: str, cfg: dict, budget: int, out_dir: Path, accelerator: str | None) -> dict | None:
    probe = " ".join(title.split()[:8])
    plan = {"persona": cfg["persona"], "intent": "summary", "probes": [probe],
            "pipeline": {k: cfg[k] for k in ("dedup", "resize", "segment", "match")}}
    shutil.rmtree(out_dir, ignore_errors=True)
    env = None
    if accelerator:
        import os
        env = {**os.environ, "VIDEO_SENSE_ACCELERATOR": accelerator}
    r = subprocess.run([sys.executable, str(SCRIPTS / "video_sense.py"), str(video), "--question", "Summarize this video.",
                        "--plan", json.dumps(plan), "--budget", str(budget), "--json", "--out-dir", str(out_dir)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1500, env=env)
    data = parse_json(r.stdout)
    if data is None:
        log(f"  run failed (exit {r.returncode}): {(r.stderr or r.stdout)[-200:].strip()}")
    return data


def parse_json(text: str) -> dict | None:
    """The report object, even when a library printed warnings before it."""
    for i in [0] + [m + 1 for m, ch in enumerate(text) if ch == "\n"]:
        if text[i:i + 1] == "{":
            try:
                return json.loads(text[i:])
            except ValueError:
                continue
    return None


def score(data: dict, ref: dict, reader: Reader) -> dict:
    from blocks import embed_fast
    paths = [Path(f["path"]) for f in data["frames"]]
    kept = embed_fast.embed_fast([str(p) for p in paths])
    visual = pm.visual_quality(ref["emb"], kept) if kept is not None else 0.0
    text = None
    if reader and len(ref["words"]) >= pm.TEXT_MIN_WORDS:
        found: set[str] = set()
        for p in paths:
            found |= reader.words(p)
        text = pm.text_recall(ref["words"], found)
    return {"tokens": data["tokens"]["images"], "native": data["tokens"]["native"], "frames": len(paths),
            "visual": visual, "text": text, "quality": pm.combine(visual, text)}


# --- results ---------------------------------------------------------------------------------

def load_results() -> list[dict]:
    if not RESULTS.exists():
        return []
    return [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_answers() -> list[dict]:
    path = RESULTS.with_name("answers.jsonl")        # written by check_answers.py
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(rec: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")


# --- skill output ----------------------------------------------------------------------------

def pipeline_of(cfg: dict) -> dict:
    return {k: cfg[k] for k in ("dedup", "resize", "segment", "match")}


def write_skill(learned: dict, tolerance: float, budget: int | None, records: list[dict]) -> None:
    LEARNED.mkdir(parents=True, exist_ok=True)
    types = {}
    for vtype, L in learned.items():
        b, d = L["best"], L["default"]
        if not b:
            continue
        types[vtype] = {"persona": b["config"]["persona"], "pipeline": pipeline_of(b["config"]), "videos": L["videos"],
                        "tokens": round(b["tokens"]), "native_tokens": round(b["native"]), "quality": round(b["quality"], 3),
                        "default_tokens": round(d["tokens"]) if d else None, "default_quality": round(d["quality"], 3) if d else None,
                        "text_recall": None if b["text"] is None else round(b["text"], 3), "basis": "coverage", "accuracy": None}
        m = pm.choose_measured(L["measured"]) if L.get("measured") else None
        if m:   # Claude's measured answer accuracy overrides the coverage score for the choice
            ceiling = next((c["accuracy"] for c in L["measured"].values() if c["config"]["dedup"] == "dense"), None)
            types[vtype].update({"persona": m["config"]["persona"], "pipeline": pipeline_of(m["config"]), "tokens": round(m["tokens"]),
                                 "native_tokens": round(m["native"]), "basis": "answers", "accuracy": round(m["accuracy"], 3),
                                 "ceiling": None if ceiling is None else round(ceiling, 3), "answer_videos": L["measured_videos"]})
    doc = {"generated": date.today().isoformat(), "tolerance": tolerance, "budget": budget,
           "runs": len(records), "videos": len({r["video"] for r in records}), "types": types}
    (LEARNED / "pipelines.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    (LEARNED / "pipelines.md").write_text(render_md(learned, doc), encoding="utf-8", newline="\n")
    log(f"wrote {LEARNED / 'pipelines.json'} and pipelines.md")


def render_md(learned: dict, doc: dict) -> str:
    L = ["# Learned pipelines", "",
         f"Generated {doc['generated']} by `eval/learn_pipelines.py` from {doc['runs']} runs on {doc['videos']} YouTube videos.",
         "Use the row that matches the video as the plan's `\"persona\"` and `\"pipeline\"`; override it when the question needs something else.", "",
         "Quality is measured against the whole video: how well the kept frames cover every second, plus how much on-screen text survives for",
         f"text-heavy videos. Each choice is the cheapest combination within {doc['tolerance']:.0%} of the best quality found for that type.",
         "Rows marked 'answers right' were measured by asking Claude questions about the video from the kept frames (`eval/check_answers.py`); rows marked",
         "'frame coverage' use only the cheap coverage score and do not show whether an answer is correct. `match` was tested only with the video title as the probe.", "",
         "| Video type | Persona | dedup | resize | segment | match | Image tokens | vs native | Measure | Score (default) | Videos |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for vtype, t in doc["types"].items():
        p = t["pipeline"]
        saved = 1 - t["tokens"] / t["native_tokens"] if t["native_tokens"] else 0
        dq = f" ({t['default_quality']:.2f})" if t["default_quality"] is not None else ""
        if t["basis"] == "answers":
            measure, score, n = "answers right", f"{t['accuracy']:.2f} (ceiling {t['ceiling']:.2f})" if t.get("ceiling") is not None else f"{t['accuracy']:.2f}", t["answer_videos"]
        else:
            measure, score, n = "frame coverage", f"{t['quality']:.2f}{dq}", t["videos"]
        L.append(f"| {vtype} | {t['persona']} | {p['dedup']} | {p['resize']} | {'on' if p['segment'] else 'off'} | "
                 f"{'on' if p['match'] else 'off'} | {t['tokens']:,} | -{saved:.0%} | {measure} | {score} | {n} |")
    L += ["", "Recognise the type by:"]
    L += [f"- **{k}**: {TYPES[k]['recognise']}" for k in doc["types"] if k in TYPES]
    L += ["", "Types with fewer than 3 videos are weak evidence; treat them as a starting point, not a rule.", "",
          "## What each block did", "",
          "Average over every combination tested for that type (quality 0-1, image tokens per video).", ""]
    for vtype, Lr in learned.items():
        if vtype not in doc["types"]:
            continue
        L += [f"### {vtype}", "", "| Block | Option | Quality | Image tokens |", "|---|---|---|---|"]
        for block in pm.BLOCKS:
            for opt, e in sorted(Lr["effects"].get(block, {}).items()):
                L.append(f"| {block} | {opt} | {e['quality']:.3f} | {e['tokens']:,.0f} |")
        L.append("")
    return "\n".join(L) + "\n"


# --- main ------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--per-type", type=int, default=2, help="videos per type")
    ap.add_argument("--types", nargs="+", choices=sorted(TYPES), default=sorted(TYPES))
    ap.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    ap.add_argument("--budget", type=int, default=6000, help="image-token budget for every run")
    ap.add_argument("--min-seconds", type=float, default=60)
    ap.add_argument("--max-seconds", type=float, default=240)
    ap.add_argument("--tolerance", type=float, default=0.02, help="quality allowed to drop below the best")
    ap.add_argument("--accelerator", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--work-dir", default=str(Path.home() / ".cache" / "video-sense" / "eval"))
    ap.add_argument("--videos-file", help="JSON list of videos to use (with a local \"file\") instead of searching YouTube")
    ap.add_argument("--save-picks", help="write the chosen videos to this JSON file (reuse it with --videos-file to resume)")
    ap.add_argument("--dry-run", action="store_true", help="only list the videos that would be used")
    ap.add_argument("--learn-only", action="store_true", help="skip running; relearn from eval/results/pipelines.jsonl")
    ap.add_argument("--no-write", action="store_true", help="print the learned table without touching the skill")
    a = ap.parse_args()

    records = load_results()
    if not a.learn_only:
        rng = random.Random(a.seed if a.seed is not None else int(time.time()))
        taken = {r["video"] for r in records}
        if a.videos_file:       # [{"id", "type", "title", "duration", "file"}]: use these videos instead of searching YouTube
            videos = [v for v in json.loads(Path(a.videos_file).read_text(encoding="utf-8")) if v["type"] in a.types]
        else:
            videos = [v for t in a.types for v in pick_videos(t, a.per_type, rng, taken, a.min_seconds, a.max_seconds)]
        for v in videos:
            log(f"{v['type']:<13} {v['id']} {v['duration']:.0f}s  {v['title'][:70]}")
        if a.save_picks:
            Path(a.save_picks).write_text(json.dumps(videos, indent=1), encoding="utf-8", newline="\n")
        if a.dry_run:
            return 0
        work = Path(a.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        reader = Reader()
        if not reader:
            log("OCR is not installed (setup.py --install --ocr): text recall and the text_safe resize are skipped")
        done = {(r["video"], pm.config_name(r["config"])) for r in records}
        for v in videos:
            path = Path(v["file"]) if v.get("file") else download(v, work)
            if not path or not path.exists():
                log(f"download failed: {v['id']}")
                continue
            t0 = time.time()
            ref = build_reference(path, work / v["id"], reader)
            log(f"{v['id']}: reference ready ({ref['seconds']} s, {len(ref['words'])} words) in {time.time() - t0:.0f} s")
            cfgs = configs_for(TYPES[v["type"]]["persona"], bool(reader))
            for i, cfg in enumerate(cfgs, 1):
                name = pm.config_name(cfg)
                if (v["id"], name) in done:
                    continue
                t1 = time.time()
                data = run_config(path, v["title"], cfg, a.budget, work / v["id"] / "run", a.accelerator)
                if data is None:
                    continue
                rec = {"video": v["id"], "type": v["type"], "title": v["title"], "duration": v["duration"], "budget": a.budget,
                       "config": cfg, "secs": round(time.time() - t1, 1), **score(data, ref, reader)}
                append(rec)
                records.append(rec)
                log(f"  {i:>2}/{len(cfgs)} {name}: {rec['tokens']} tokens, quality {rec['quality']:.3f}")
            shutil.rmtree(work / v["id"], ignore_errors=True)
            if not v.get("file"):
                path.unlink(missing_ok=True)       # only delete what this run downloaded

    if not records:
        log("no results to learn from")
        return 1
    answers = load_answers()
    learned = pm.learn(records, a.tolerance, answers=answers)
    for vtype, L in learned.items():
        b = L["best"]
        log(f"{vtype}: {L['videos']} video(s); best {pm.config_name(b['config'])} -> {b['tokens']:.0f} tokens, quality {b['quality']:.3f}")
    if not a.no_write:
        write_skill(learned, a.tolerance, records[-1].get("budget"), records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
