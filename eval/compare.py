#!/usr/bin/env python3
"""Accuracy / tokens per method with 95% bootstrap CIs (1,000 resamples, seed 0). Reads eval/results/*.csv."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
FIELDS = ["qid", "method", "budget", "k", "image_tokens", "input_tokens", "answer", "correct", "latency_s"]


def boot_ci(x: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load(pattern: str = "*.csv") -> list[dict]:
    rows = []
    for p in sorted(RESULTS.glob(pattern)):
        with open(p, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def summarize(rows: list[dict]) -> dict:
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], int(r["budget"]))].append(r)
    out = {}
    for key, rs in sorted(g.items()):
        c = np.array([float(r["correct"]) for r in rs])
        lo, hi = boot_ci(c)
        out[key] = {"n": len(rs), "acc": float(c.mean()), "ci": (lo, hi), "image_tokens": float(np.mean([float(r["image_tokens"]) for r in rs]))}
    return out


def go_no_go(summary: dict, base="claude_video", ours="video-sense", budget=3000) -> str:
    if (base, budget) not in summary or (ours, budget) not in summary:
        return "insufficient data"
    gain = summary[(ours, budget)]["acc"] - summary[(base, budget)]["acc"]
    cheap = summary.get((ours, 1000), {}).get("acc", -1) >= summary[(base, budget)]["acc"]
    return "GO" if gain >= 0.03 or cheap else "ITERATE" if gain > 0 else "STOP"


if __name__ == "__main__":
    s = summarize(load())
    for (m, b), v in s.items():
        print(f"{m:24s} budget={b:5d} n={v['n']:4d} acc={v['acc']:.3f} CI=[{v['ci'][0]:.3f},{v['ci'][1]:.3f}] img_tokens={v['image_tokens']:.0f}")
    print("decision:", go_no_go(s))
