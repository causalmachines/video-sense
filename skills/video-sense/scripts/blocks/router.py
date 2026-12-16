"""Plan validation and the fallback router (§5.4, §5 Step 11)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import personas, timeparse
from .params import DEFAULT_BUDGET
from .types import Plan

INTENTS = ["summary", "locate", "detail", "attribute", "count", "order", "cause", "compare", "steps",
           "yesno", "last_seen", "speech", "window", "followup", "multi"]
NEEDS_PROBES = {"locate", "detail", "attribute", "count", "order", "cause", "compare", "yesno", "last_seen"}
DEFAULT_RELATION = {"order": "after", "cause": "before"}
QWORDS = set("how many times does do did is are was were what which who whom whose when where why the a an of in on at to for "
             "and or with this that it video clip number count often much".split())

RULES = [  # (regex, intent, relation) - first match wins; rows 1-2 are handled in code
    (r"\bhow many\b|\bcount\b|\bnumber of times\b|\bhow often\b", "count", None),
    (r"\b(after|afterwards|then|next|following)\b", "order", "after"),
    (r"\bwhy\b|\bcause[sd]?\b|\bbefore\b|\bled to\b|\breason\b", "cause", "before"),
    (r"\b(compare|difference|changed?|versus|vs\.?)\b", "compare", None),
    (r"\bwhere (did|is|was)\b.*\b(leave|left|put|place[d]?)\b|\blast (seen|time)\b", "last_seen", None),
    (r"\b(say|said|mention(ed)?|talk(ed)? about|explain(ed)?)\b", "speech", None),
    (r"\b(summari[sz]e|overview|about|gist|tl;?dr)\b", "summary", None),
    (r"\b(steps?|how to|procedure|recipe|process)\b", "steps", None),
    (r"\b(what (colou?r|brand|model|size)|wearing|which (one|color))\b", "attribute", None),
    (r"\b(read|text|written|number|code|error|label|says on)\b", "detail", None),
    (r"^(is|are|does|do|did|was|were|can|has|have)\b", "yesno", None),
]


def _valid_probe(p) -> bool:
    return isinstance(p, str) and len(p) <= 80 and 2 <= len(p.split()) <= 12


def fallback_probe(question: str, intent: str) -> list[str]:
    q = question.lower()
    if intent == "count":
        q = re.sub(r"^\s*how many times (does|do|did|is|are)\s+", "", q)
    words = [w for w in re.findall(r"[a-z0-9'\-]+", q) if w not in QWORDS and w not in
             {"after", "before", "then", "next", "why", "last", "seen"}]
    if not words:
        return []
    probe = " ".join(words[:12])
    if len(probe.split()) < 2:
        probe = (probe + " visible").strip()
    return [probe[:80]]


def validate_plan(raw: dict, duration: float, question: str = "", cfg_budget: int = DEFAULT_BUDGET,
                  _nested: bool = False) -> tuple[Plan | None, list[str]]:
    """Repair a plan dict. Returns (Plan | None, notes). None => caller uses the fallback router."""
    notes: list[str] = []
    if not isinstance(raw, dict) or raw.get("intent") not in INTENTS:
        return None, ["plan invalid: unknown intent"]
    intent = raw["intent"]
    if _nested and intent == "multi":
        intent = "locate"
        notes.append("nested multi -> locate")
    probes_in = raw.get("probes") or []
    if not isinstance(probes_in, list):
        probes_in = []
    probes = [p.strip() for p in probes_in[:4] if _valid_probe(p.strip() if isinstance(p, str) else p)]
    if len(probes) != len(probes_in[:4]) or len(probes_in) > 4:
        notes.append("probes repaired")
    if not probes and intent in NEEDS_PROBES and question:
        probes = fallback_probe(question, intent) or [question[:80]]
        notes.append("no valid probes: used the question")
    relation = raw.get("relation")
    if relation not in ("after", "before", "between"):
        relation = DEFAULT_RELATION.get(intent)
    try:
        win = float(raw.get("anchor_window_s", 30))
    except (TypeError, ValueError):
        win = 30.0
    win = min(300.0, max(2.0, win))
    tr = raw.get("time_range")
    time_range = None
    if isinstance(tr, (list, tuple)) and len(tr) == 2:
        try:
            a, b = float(tr[0]), float(tr[1])
            a, b = max(0.0, a), min(duration, b) if duration else b
            if a < b:
                time_range = (a, b)
            else:
                notes.append("time_range dropped")
        except (TypeError, ValueError):
            notes.append("time_range dropped")
    detail = raw.get("detail") if raw.get("detail") in ("normal", "high") else "normal"
    try:
        budget = int(raw.get("budget_tokens", cfg_budget))
    except (TypeError, ValueError):
        budget = cfg_budget
    budget = min(20000, max(200, budget))
    subs: list[Plan] = []
    if intent == "multi":
        for sp in (raw.get("sub_plans") or [])[:3]:
            p, n = validate_plan(sp, duration, question, cfg_budget, _nested=True)
            if p:
                subs.append(p)
            notes += n
        if not subs:
            intent = "locate"
            notes.append("multi without usable sub_plans -> locate")
    plan = Plan(intent=intent, probes=probes, relation=relation, anchor_window_s=win, time_range=time_range,
                detail=detail, budget_tokens=budget, sub_plans=subs, source="claude")
    plan.notes = ["plan repaired: " + "; ".join(notes)] if notes else []
    return plan, plan.notes


def load_plan_arg(arg: str) -> dict | None:
    try:
        text = Path(arg[1:]).expanduser().read_text(encoding="utf-8") if arg.startswith("@") else arg
        return json.loads(text)
    except (OSError, ValueError):
        return None


def fallback_route(question: str, duration: float, has_last_answer: bool = False) -> Plan:
    q = question.strip().lower()
    tr = timeparse.find_range(q, duration)
    if tr:
        a, b = max(0.0, tr[0]), min(duration, tr[1])
        if a < b:
            return Plan(intent="window", time_range=(a, b), source="fallback")
    if has_last_answer and re.search(r"\b(zoom|closer|enhance|that frame|that part)\b", q):
        return Plan(intent="followup", source="fallback")
    for rx, intent, rel in RULES:
        if re.search(rx, q):
            break
    else:
        intent, rel = ("locate", None) if q else ("summary", None)
    probes = fallback_probe(question, intent) if intent in NEEDS_PROBES else []
    return Plan(intent=intent, probes=probes, relation=rel or DEFAULT_RELATION.get(intent), source="fallback")


def persona_name(args) -> str:
    """--persona wins, then the plan's "persona", else generic."""
    if getattr(args, "persona", None):
        return args.persona
    raw = load_plan_arg(args.plan) if getattr(args, "plan", None) else None
    name = raw.get("persona") if isinstance(raw, dict) else None
    return name if isinstance(name, str) and name in personas.PERSONAS else personas.DEFAULT


def pipeline_request(args) -> tuple[object, list[str]]:
    """(the plan's "pipeline" value, intents), read before indexing because it decides what gets built."""
    if getattr(args, "zoom", None):
        return None, ["followup"]
    raw = load_plan_arg(args.plan) if getattr(args, "plan", None) else None
    if not isinstance(raw, dict) or raw.get("intent") not in INTENTS:
        return None, [fallback_route(args.question, 1e9).intent]
    intents = [raw["intent"]]
    if raw["intent"] == "multi":
        intents = [s.get("intent") for s in raw.get("sub_plans") or [] if isinstance(s, dict)] or ["locate"]
    return raw.get("pipeline"), intents


def route(args, duration: float, has_last_answer: bool = False, cfg_budget: int = DEFAULT_BUDGET) -> Plan:
    """args needs: question, plan, budget, detail, start, end (any may be None)."""
    notes: list[str] = []
    plan = None
    if getattr(args, "plan", None):
        raw = load_plan_arg(args.plan)
        if raw is None:
            notes.append("plan invalid: not JSON; used fallback router")
        else:
            plan, n = validate_plan(raw, duration, args.question, cfg_budget)
            if plan is None:
                notes += n + ["used fallback router"]
    if plan is None:
        plan = fallback_route(args.question, duration, has_last_answer)
    plan.notes = list(dict.fromkeys(plan.notes + notes))
    if plan.intent in ("detail", "attribute"):
        plan.detail = "high"
    elif getattr(args, "detail", None) == "high":
        plan.detail = "high"
    if getattr(args, "budget", None):
        plan.budget_tokens = args.budget
    elif not getattr(args, "plan", None) or plan.source == "fallback":
        plan.budget_tokens = cfg_budget
    if getattr(args, "start", None) is not None or getattr(args, "end", None) is not None:
        a = args.start if args.start is not None else 0.0
        b = args.end if args.end is not None else duration
        if a < b:
            plan.time_range = (a, b)
    return plan
