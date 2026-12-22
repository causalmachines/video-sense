"""Scoring and learning for the pipeline study (`learn_pipelines.py`). Pure functions, no video or model code.

Quality has two parts, both measured against the whole video sampled at 1 frame per second:
- visual: how well the kept frames stand in for every second of the video (centred embedding similarity);
- text:   how many of the on-screen words survive in the frames as delivered (after resizing). Only counted when
          the video shows a meaningful amount of text.
Neither measures whether Claude answers a question correctly; they measure what the frames still contain.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

TEXT_MIN_WORDS = 40          # below this the video is not text-heavy and text recall is ignored
BLOCKS = ("dedup", "segment", "match", "resize")


def words(lines) -> set[str]:
    """Lower-case words of three or more characters, from OCR lines."""
    return {w for line in lines for w in re.findall(r"[a-z0-9]{3,}", str(line).lower())}


def text_recall(reference: set[str], found: set[str]) -> float:
    return len(reference & found) / len(reference) if reference else 1.0


def visual_quality(reference: np.ndarray, kept: np.ndarray) -> float:
    """Mean over reference seconds of the best similarity to any kept frame, in [0, 1].

    Embeddings are centred on the video's own mean first, so two frames of the same scene score near 1 and
    frames of different scenes score near 0 (raw cosine similarity of pooled features is high for everything).
    """
    if len(reference) == 0 or len(kept) == 0:
        return 0.0
    mu = reference.mean(axis=0, keepdims=True)

    def unit(x):
        x = x - mu
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    best = (unit(reference) @ unit(kept).T).max(axis=1)
    return float(np.clip(best, 0.0, 1.0).mean())


def combine(visual: float, text: float | None) -> float:
    """Overall quality: visual alone, or half visual and half text for text-heavy videos."""
    return visual if text is None else 0.5 * visual + 0.5 * text


def config_name(c: dict) -> str:
    return f"{c['persona']}|dedup={c['dedup']}|resize={c['resize']}|segment={'on' if c['segment'] else 'off'}|match={'on' if c['match'] else 'off'}"


# --- learning ------------------------------------------------------------------------------

def aggregate(records: list[dict]) -> dict[str, dict[str, dict]]:
    """{type: {config name: {"config", "n", "quality", "tokens", "native", "text"}}}, averaged over videos."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["type"], config_name(r["config"]))].append(r)
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for (vtype, name), rs in groups.items():
        texts = [r["text"] for r in rs if r.get("text") is not None]
        out[vtype][name] = {
            "config": rs[0]["config"], "n": len(rs),
            "quality": float(np.mean([r["quality"] for r in rs])),
            "tokens": float(np.mean([r["tokens"] for r in rs])),
            "native": float(np.mean([r["native"] for r in rs])),
            "text": float(np.mean(texts)) if texts else None,
        }
    return out


def choose(configs: dict[str, dict], tolerance: float = 0.02, min_videos: int = 1) -> dict | None:
    """Cheapest config whose quality is within `tolerance` of the best one (only configs seen on enough videos)."""
    pool = [c for c in configs.values() if c["n"] >= min_videos]
    if not pool:
        return None
    top = max(c["quality"] for c in pool)
    ok = [c for c in pool if c["quality"] >= top - tolerance]
    return min(ok, key=lambda c: (c["tokens"], -c["quality"]))


def frontier(configs: dict[str, dict]) -> list[dict]:
    """Configs that no other config beats on both tokens and quality, cheapest first."""
    pool = sorted(configs.values(), key=lambda c: (c["tokens"], -c["quality"]))
    out, best = [], -1.0
    for c in pool:
        if c["quality"] > best + 1e-9:
            out.append(c)
            best = c["quality"]
    return out


def block_effects(configs: dict[str, dict]) -> dict[str, dict[str, dict]]:
    """For each block option, the average quality and tokens over all configs that use it."""
    acc: dict[tuple, list[dict]] = defaultdict(list)
    for c in configs.values():
        for b in BLOCKS:
            acc[(b, str(c["config"][b]))].append(c)
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for (b, opt), cs in acc.items():
        out[b][opt] = {"quality": float(np.mean([c["quality"] for c in cs])), "tokens": float(np.mean([c["tokens"] for c in cs])),
                       "configs": len(cs)}
    return out


def learn(records: list[dict], tolerance: float = 0.02, baseline_name: str | None = None, answers: list[dict] | None = None) -> dict:
    """Everything the skill needs, per video type."""
    agg = aggregate(records)
    measured = accuracy_table(answers or [])
    result = {}
    for vtype, configs in sorted(agg.items()):
        best = choose(configs, tolerance)
        base = configs.get(baseline_name_for(vtype, configs, baseline_name))
        videos = sorted({r["video"] for r in records if r["type"] == vtype})
        result[vtype] = {
            "videos": len(videos), "best": best, "default": base, "frontier": frontier(configs),
            "effects": block_effects(configs),
            "max_quality": max(c["quality"] for c in configs.values()),
            "measured": measured.get(vtype),
            "measured_videos": len({a["video"] for a in answers or [] if a["type"] == vtype}),
        }
    return result


def baseline_name_for(vtype: str, configs: dict[str, dict], explicit: str | None) -> str | None:
    """The persona's default pipeline (dedup 'default'), used to say how much the learned choice improves on it."""
    if explicit:
        return explicit
    return next((n for n, c in configs.items() if c["config"]["dedup"] == "default"), None)


# --- answer accuracy (see check_answers.py) --------------------------------------------------

DENSE = {"dedup": "dense", "resize": "dense", "segment": True, "match": False}   # the reference frames themselves: the ceiling


def parse_model_json(text: str):
    """The first JSON array or object in a model reply, or None."""
    import json
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                return decoder.raw_decode(text[i:])[0]
            except ValueError:
                continue
    return None


def coerce_scores(raw, n: int) -> list[float]:
    """Judge output to n scores in {0, 0.5, 1}; missing or malformed entries count as wrong."""
    items = raw.get("scores") if isinstance(raw, dict) else raw
    out = []
    for i in range(n):
        try:
            v = float(items[i])
        except (TypeError, ValueError, IndexError):
            v = 0.0
        out.append(min((0.0, 0.5, 1.0), key=lambda x: abs(x - v)))
    return out


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or np.std(xs) == 0 or np.std(ys) == 0:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def accuracy_table(answers: list[dict]) -> dict[str, dict[str, dict]]:
    """{type: {config name: {config, n, accuracy, tokens, native}}} averaged over videos."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in answers:
        groups[(r["type"], config_name(r["config"]))].append(r)
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for (vtype, name), rs in groups.items():
        out[vtype][name] = {"config": rs[0]["config"], "n": len(rs), "accuracy": float(np.mean([r["accuracy"] for r in rs])),
                            "tokens": float(np.mean([r["tokens"] for r in rs])), "native": float(np.mean([r["native"] for r in rs]))}
    return out


def choose_measured(table: dict[str, dict], tolerance: float = 0.05) -> dict | None:
    """Cheapest tested config whose answer accuracy is within `tolerance` of the best real (non-dense) config."""
    pool = [c for c in table.values() if c["config"]["dedup"] != "dense"]
    if not pool:
        return None
    top = max(c["accuracy"] for c in pool)
    return min((c for c in pool if c["accuracy"] >= top - tolerance), key=lambda c: (c["tokens"], -c["accuracy"]))


def proxy_agreement(answers: list[dict], records: list[dict]) -> tuple[float | None, int]:
    """Correlation between the cheap quality score and measured answer accuracy, over runs that have both."""
    proxy = {(r["video"], config_name(r["config"])): r["quality"] for r in records}
    pairs = [(proxy[k], a["accuracy"]) for a in answers if (k := (a["video"], config_name(a["config"]))) in proxy
             and a["config"]["dedup"] != "dense"]
    return pearson([p for p, _ in pairs], [q for _, q in pairs]), len(pairs)
