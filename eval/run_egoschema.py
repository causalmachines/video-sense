#!/usr/bin/env python3
"""EgoSchema runner. Needs ANTHROPIC_API_KEY, `pip install anthropic`, and the videos + questions JSONL you downloaded.

questions.jsonl rows: {"qid", "video", "question", "options": ["A..", ...], "answer": "A"}
Usage: run_egoschema.py QUESTIONS.jsonl --method uniform|video-sense|claude_video --budget 1000,3000,8000 --model <claude-model-id>
"""
import argparse
import base64
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import methods  # noqa: E402
from compare import FIELDS  # noqa: E402


def frames_for(method: str, row: dict, budget: int, tmp: Path) -> list[tuple[float, str]]:
    from blocks import probe as pr
    info = pr.probe(Path(row["video"]))
    if method == "uniform":
        ts = methods.uniform(row["video"], info["duration"], info["width"], info["height"], budget)
        out = []
        for i, t in enumerate(ts):
            p = tmp / f"u{i}.jpg"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(t), "-i", row["video"], "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "3", str(p)], check=True)
            out.append((t, str(p)))
        return out
    r = methods.video_sense(row["video"], row["question"], budget, extra=("--out-dir", str(tmp)))
    return [(f["t"], f["path"]) for f in r["frames"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--method", default="video-sense")
    ap.add_argument("--budget", default="1000,3000,8000")
    ap.add_argument("--model", required=True, help="pinned Claude model id (record in eval/README.md)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    import anthropic
    client = anthropic.Anthropic()
    rows = [json.loads(l) for l in open(a.questions, encoding="utf-8")][: a.limit]
    out = Path(__file__).parent / "results" / f"{a.method}_egoschema.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for budget in map(int, a.budget.split(",")):
            for row in rows:
                t0 = time.time()
                tmp = Path(tempfile.mkdtemp())
                frames = frames_for(a.method, row, budget, tmp)
                content = []
                for t, p in sorted(frames):
                    content += [{"type": "text", "text": f"[t={int(t) // 60:02d}:{int(t) % 60:02d}]"},
                                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(Path(p).read_bytes()).decode()}}]
                opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(row["options"]))
                content.append({"type": "text", "text": f"{row['question']}\n{opts}\nAnswer with a single letter."})
                msg = client.messages.create(model=a.model, max_tokens=5, temperature=0, messages=[{"role": "user", "content": content}])
                ans = msg.content[0].text.strip()[:1].upper()
                w.writerow({"qid": row["qid"], "method": a.method, "budget": budget, "k": len(frames), "image_tokens": 0,
                            "input_tokens": msg.usage.input_tokens, "answer": ans, "correct": int(ans == row["answer"]),
                            "latency_s": round(time.time() - t0, 2)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
