#!/usr/bin/env python3
"""accuracy_vs_tokens.png from eval/results (needs matplotlib)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare import load, summarize

s = summarize(load())
fig, ax = plt.subplots(figsize=(6, 4))
for m in sorted({k[0] for k in s}):
    pts = sorted((v["image_tokens"], v["acc"]) for k, v in s.items() if k[0] == m)
    ax.plot(*zip(*pts), marker="o", label=m)
ax.set_xlabel("image tokens"); ax.set_ylabel("accuracy"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(Path(__file__).parent / "results" / "accuracy_vs_tokens.png", dpi=150)
