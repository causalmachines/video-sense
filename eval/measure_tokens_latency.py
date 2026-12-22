#!/usr/bin/env python3
"""Token and latency measurement: with video-sense vs without it, per video.

For every (video, question) pair it records

  WITH video-sense
    - image tokens of the frames video-sense picked (the report's `tokens.images`)
    - wall-clock latency of the run: cold (`--no-cache`, index built) and warm (index cached)
  WITHOUT video-sense
    - native      : every second at full resolution (the report's `tokens.native`)
    - claude_video: the claude-video default frame count at M-tier size (`tokens.baseline`)
    - wall-clock latency of cutting those frames with ffmpeg (what the naive path pays before the model sees anything)

Token numbers are image-token estimates from the repo's own formula (ceil(w/28) * ceil(h/28) per image, per-image cap
applied). They exclude text, transcript and audio, and are not billed API tokens. Latency covers frame selection or
extraction only, not the model's inference time.

Usage
  python eval/measure_tokens_latency.py a.mp4 b.mov --question "Summarize this video."
  python eval/measure_tokens_latency.py --manifest eval/my_videos.jsonl --repeats 3 --budget 3000

Manifest: one JSON object per line: {"video": "...", "question": "...", "plan": {...} (optional), "budget": 3000 (optional)}.
Without a plan, video-sense's fallback router is used (no Claude in the loop), so probes are the raw question.

Writes eval/results/token_latency.csv and eval/results/token_latency.md, and prints the table.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "skills/video-sense/scripts"))

from blocks.budget import tier_size  # noqa: E402
from blocks.report import auto_frames  # noqa: E402

SCRIPT = ROOT / "skills/video-sense/scripts/video_sense.py"
RESULTS = Path(__file__).resolve().parent / "results"
DEFAULT_QUESTION = "Summarize this video."


def run_video_sense(video: str, question: str, plan: str | None, budget: int | None, no_cache: bool) -> tuple[dict, float]:
    cmd = [sys.executable, str(SCRIPT), video, "--question", question, "--json"]
    if plan:
        cmd += ["--plan", plan]
    if budget:
        cmd += ["--budget", str(budget)]
    if no_cache:
        cmd.append("--no-cache")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"video_sense exit {proc.returncode} on {video}: {proc.stderr.strip()[-400:]}")
    out = proc.stdout
    return json.loads(out[out.index("{"):]), wall


def ffprobe_size(video: str) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0:s=x", video], capture_output=True, text=True, check=True).stdout.strip()
    w, h = out.split("x")[:2]
    return int(w), int(h)


def time_ffmpeg(video: str, vf: str) -> float:
    """Wall-clock seconds to write JPEGs for a video filter chain into a throwaway directory."""
    with tempfile.TemporaryDirectory(prefix="vs-meas-") as d:
        t0 = time.perf_counter()
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", vf, "-q:v", "3", str(Path(d) / "%05d.jpg")],
                       check=True, capture_output=True)
        return time.perf_counter() - t0


def measure_without(video: str, duration: float, w: int, h: int) -> dict:
    """Extraction latency of the two non-video-sense paths."""
    native = time_ffmpeg(video, "fps=1")
    n = auto_frames(duration)
    mw, mh = tier_size("M", w, h)
    baseline = time_ffmpeg(video, f"fps={n}/{max(duration, 1.0):.3f},scale={mw}:{mh}")
    return {"native_extract_s": native, "baseline_extract_s": baseline}


def med(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def pct(saved: int, ref: int) -> float:
    return round(100 * saved / ref, 1) if ref else 0.0


def measure_row(job: dict, repeats: int, baseline_latency: bool) -> dict:
    video, question = job["video"], job["question"]
    plan = json.dumps(job["plan"]) if isinstance(job.get("plan"), dict) else job.get("plan")
    cold, warm, build, hits = [], [], [], []
    rep: dict = {}
    for _ in range(repeats):
        rep, wall = run_video_sense(video, question, plan, job.get("budget"), no_cache=True)
        cold.append(wall)
        build.append(rep["index"]["build_s"])
        rep, wall = run_video_sense(video, question, plan, job.get("budget"), no_cache=False)
        warm.append(wall)
        hits.append(bool(rep["index"]["cached"]))
    t = rep["tokens"]
    row = {
        "video": Path(video).name, "question": question, "duration_s": round(rep["duration"], 1),
        "frames": len(rep["frames"]), "intent": rep["plan"]["intent"], "confidence": rep["confidence"]["level"],
        "tokens_video_sense": t["images"], "tokens_native": t["native"], "tokens_claude_video": t["baseline"],
        "saved_vs_native_pct": pct(t["native"] - t["images"], t["native"]),
        "saved_vs_claude_video_pct": pct(t["baseline"] - t["images"], t["baseline"]),
        "vs_cold_s": round(med(cold), 2), "vs_warm_s": round(med(warm), 2), "vs_index_build_s": round(med(build), 2),
        "warm_run_hit_cache": all(hits),
        "native_extract_s": "", "baseline_extract_s": "",
    }
    if baseline_latency:
        w, h = ffprobe_size(video)
        ex = [measure_without(video, rep["duration"], w, h) for _ in range(repeats)]
        row["native_extract_s"] = round(med([e["native_extract_s"] for e in ex]), 2)
        row["baseline_extract_s"] = round(med([e["baseline_extract_s"] for e in ex]), 2)
    return row


def markdown(rows: list[dict], repeats: int) -> str:
    L = [f"# Tokens and latency, with vs without video-sense (median of {repeats})", "",
         "Image-token estimates (ceil(w/28)*ceil(h/28) per image). Latency is frame selection/extraction only, not model inference.", "",
         "| Video | Dur (s) | Frames | Tokens: video-sense | claude-video | native | Saved vs claude-video | Saved vs native | "
         "VS cold (s) | VS warm (s) | ffmpeg 1fps native (s) | ffmpeg baseline (s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['video']} | {r['duration_s']} | {r['frames']} | {r['tokens_video_sense']} | {r['tokens_claude_video']} | "
                 f"{r['tokens_native']} | {r['saved_vs_claude_video_pct']}% | {r['saved_vs_native_pct']}% | {r['vs_cold_s']} | "
                 f"{r['vs_warm_s']} | {r['native_extract_s']} | {r['baseline_extract_s']} |")
    if len(rows) > 1:
        vs, nat, base = (sum(r[k] for r in rows) for k in ("tokens_video_sense", "tokens_native", "tokens_claude_video"))
        L += ["", f"**Total across {len(rows)} runs:** video-sense {vs} · claude-video {base} · native {nat} image tokens "
                  f"(saved {pct(base - vs, base)}% vs claude-video, {pct(nat - vs, nat)}% vs native)."]
    bad = [r["video"] for r in rows if not r["warm_run_hit_cache"]]
    if bad:
        L += ["", "Warning: the warm run did not hit the index cache for: " + ", ".join(bad) + ". Treat its warm latency as cold."]
    return "\n".join(L) + "\n"


def load_jobs(args) -> list[dict]:
    jobs = []
    if args.manifest:
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                j = json.loads(line)
                j.setdefault("question", args.question)
                j.setdefault("budget", args.budget)
                jobs.append(j)
    for v in args.videos:
        jobs.append({"video": v, "question": args.question, "budget": args.budget})
    for j in jobs:
        j["video"] = str(Path(j["video"]).expanduser())
        if not Path(j["video"]).is_file():
            sys.exit(f"video not found: {j['video']}")
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", help="local video files")
    ap.add_argument("--manifest", help="JSONL of {video, question, plan?, budget?}")
    ap.add_argument("--question", default=DEFAULT_QUESTION, help="question for videos without their own")
    ap.add_argument("--budget", type=int, default=None, help="image-token budget (default: the configured one)")
    ap.add_argument("--repeats", type=int, default=3, help="runs per video; the median is reported")
    ap.add_argument("--skip-baseline-latency", action="store_true", help="skip timing ffmpeg for the without-video-sense paths")
    ap.add_argument("--out-prefix", default=str(RESULTS / "token_latency"), help="writes <prefix>.csv and <prefix>.md")
    args = ap.parse_args()

    jobs = load_jobs(args)
    if not jobs:
        ap.error("give at least one video or --manifest")
    if not args.skip_baseline_latency and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        sys.exit("ffmpeg/ffprobe not found; install them or pass --skip-baseline-latency")

    rows = []
    for i, job in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {Path(job['video']).name}: {job['question'][:60]}", file=sys.stderr)
        rows.append(measure_row(job, args.repeats, not args.skip_baseline_latency))

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(prefix.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = markdown(rows, args.repeats)
    prefix.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {prefix.with_suffix('.csv')} and {prefix.with_suffix('.md')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
