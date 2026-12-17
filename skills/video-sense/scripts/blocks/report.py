"""Markdown and JSON reports (§5.7, §5.8)."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .budget import tokens
from .params import MAX_TOKENS_PER_IMAGE, Z_CONF_HIGH
from .types import Pick, Plan, mmss


def auto_frames(duration: float) -> int:
    if duration <= 30:
        n = max(12, math.ceil(duration))
    elif duration <= 60:
        n = 40
    elif duration <= 180:
        n = 60
    elif duration <= 600:
        n = 80
    else:
        n = 100
    return min(100, n)


def baseline_tokens(duration: float, src_w: int, src_h: int) -> int:
    from .budget import tier_size
    w, h = tier_size("M", src_w, src_h)
    return auto_frames(duration) * tokens(w, h)


def native_tokens(duration: float, src_w: int, src_h: int) -> int:
    """Image tokens for watching the whole video unfiltered: one frame per second at source resolution,
    shrunk only as far as the per-image cap requires. Audio and transcript are not counted."""
    w, h = src_w, src_h
    while tokens(w, h) > MAX_TOKENS_PER_IMAGE:
        w, h = int(w * 0.99), int(h * 0.99)
    return max(1, math.ceil(duration)) * tokens(w, h)


def savings_line(used: int, native: int) -> str:
    saved = native - used
    pct = round(100 * abs(saved) / native) if native else 0
    what = f"saved {_k(saved)} tokens ({pct}%)" if saved >= 0 else f"used {_k(-saved)} MORE tokens ({pct}% over)"
    return f"{what} compared with native video ({_k(native)}: every second at full resolution)"


def plan_dict(plan: Plan) -> dict:
    return {"intent": plan.intent, "source": plan.source, "probes": plan.probes, "relation": plan.relation,
            "anchor_window_s": plan.anchor_window_s, "time_range": list(plan.time_range) if plan.time_range else None,
            "detail": plan.detail, "budget_tokens": plan.budget_tokens,
            "sub_plans": [plan_dict(s) for s in plan.sub_plans]}


def _k(n: int) -> str:
    return f"~{n / 1000:.1f}k" if n >= 1000 else f"~{n}"


def _anchor_line(plan: Plan, picks: list[Pick]) -> str:
    anchors = [p for p in picks if p.role == "anchor"]
    s = ""
    if anchors:
        s += f" · anchor={mmss(anchors[0].t)}"
        if plan.relation:
            s += f" · window={plan.anchor_window_s:g} s {plan.relation}"
    return s


def build(source_name: str, info: dict, index_cached: bool, build_s: float, plan: Plan, confidence: dict, picks: list[Pick],
          image_tokens: int, events, notes: list[str], transcript_lines: list[dict], has_sem: bool, first_run_privacy: bool = False,
          json_mode: bool = False, persona=None, pipeline: str = ""):
    dur, w, h = info["duration"], info["width"], info["height"]
    base = baseline_tokens(dur, w, h)
    native = native_tokens(dur, w, h)
    if json_mode:
        d = {"source": source_name, "duration": dur,
                "index": {"cached": index_cached, "build_s": build_s}, "plan": plan_dict(plan),
                "confidence": {"level": confidence["level"], "top_z": round(confidence["top_z"], 2)},
                "frames": [{"path": p.path, "t": p.t, "event": p.event, "tier": p.tier, "role": p.role, **({"width": p.width} if p.width else {}),
                            "z": round(p.score, 2), "why": p.why} for p in picks],
                "tokens": {"images": image_tokens, "budget": plan.budget_tokens, "baseline": base,
                           "native": native, "saved": native - image_tokens},
                "notes": notes, "transcript": transcript_lines}
        if persona and persona.name != "generic":
            d |= {"persona": persona.name, "answer_format": persona.answer}
        if pipeline:
            d["pipeline"] = pipeline
        return d
    ev = {e.id: e for e in events}
    L = ["# video-sense report"]
    L.append(f"- Source: {source_name} · {mmss(dur)} · {w}×{h} · index: " + ("cached" if index_cached else f"built in {build_s:.1f} s"))
    L.append(f"- Plan: intent={plan.intent} · source={plan.source} · probes={json.dumps(plan.probes, ensure_ascii=False)}" + _anchor_line(plan, picks))
    if persona and persona.name != "generic":
        L.append(f"- Persona: {persona.name}")
    if pipeline:
        L.append(f"- Pipeline: {pipeline}")
    L.append(f"- Confidence: {confidence['level']} (top z={confidence['top_z']:.1f})")
    L.append(f"- Frames: {len(picks)} · {_k(image_tokens)} image tokens (budget {plan.budget_tokens}) · baseline (claude-video default): {_k(base)}")
    L.append(f"- Token savings: {savings_line(image_tokens, native)}")
    for n in notes:
        L.append(f"- Note: {n}")
    if first_run_privacy:
        L.append("- Note: local videos are processed entirely on this machine; only the selected frames leave it.")
    L += ["", "## Frames — open every path with the Read tool"]
    by_screen = persona is not None and plan.intent in persona.own_intents
    for n, p in enumerate(picks, 1):
        e = ev.get(p.event)
        span = f"event {p.event} ({mmss(e.start)}–{mmss(e.end)})" if e else f"event {p.event}"
        L.append(f"{n}. `{p.path}` · t={mmss(p.t)} · {span} · " + (f"{p.width}px" if p.width else p.tier) + f" · {p.role}" + ("" if by_screen else f" · z={p.score:.1f}") + f" — {p.why}")
    if has_sem:
        top = sorted(events, key=lambda e: (-e.z, e.start))[:10]
        L += ["", "## Events (top 10 by relevance)", "| # | Span | z | Transcript |", "|---|---|---|---|"]
        for e in top:
            line = next((s["text"] for s in transcript_lines if s["end"] >= e.start and s["start"] <= e.end), "")
            L.append(f"| {e.id} | {mmss(e.start)}–{mmss(e.end)} | {e.z:.1f} | {('“' + line[:60] + '”') if line else ''} |")
    if transcript_lines:
        L += ["", "## Transcript (matching lines)"]
        L += [f"[{mmss(s['start'])}] {s['text']}" for s in transcript_lines[:persona.transcript_lines if persona else 12]]
    if persona and persona.answer:
        L += ["", "## How to answer", persona.answer]
    L += ["", "## Next steps for Claude",
          "- To read small text: `--zoom " + (mmss(picks[0].t) if picks else "mm:ss") + "`",
          "- To try another intent: rerun with `--plan '{...}'`"]
    return "\n".join(L) + "\n"
