"""Token-budget packing (§5 Step 14)."""
from __future__ import annotations

from .budget import tier_tokens
from .params import MAX_L, MAX_L_HIGH, PICK_DEDUP_S
from .types import Pick, Plan

ROLE_ORDER = {"anchor": 0, "primary": 1, "zoom": 2, "context": 3, "coverage": 4}
CHAIN = {"L": ["L", "M", "S"], "M": ["M", "S"], "S": ["S"]}


def pack(picks: list[Pick], plan: Plan, src_w: int, src_h: int, budget: int | None = None) -> tuple[list[Pick], list[str]]:
    notes: list[str] = []
    budget = plan.budget_tokens if budget is None else budget
    if not picks:
        return [], notes
    order = sorted(picks, key=lambda p: (ROLE_ORDER.get(p.role, 9), -p.score, p.t))
    max_l = MAX_L_HIGH if plan.detail == "high" else MAX_L
    seen_l = 0
    for p in order:
        if p.tier == "L":
            if seen_l >= max_l:
                p.tier = "M"
            else:
                seen_l += 1
    used, kept = 0, []
    for p in order:
        if any(abs(p.t - k.t) < PICK_DEDUP_S for k in kept):
            continue
        for tier in CHAIN[p.tier]:
            c = tier_tokens(tier, src_w, src_h)
            if used + c <= budget:
                p.tier, used = tier, used + c
                kept.append(p)
                break
    if not kept:
        p = order[0]
        p.tier = "S"
        kept.append(p)
        notes.append("budget below one frame")
    return sorted(kept, key=lambda p: (p.t, ROLE_ORDER.get(p.role, 9))), notes


def total_tokens(picks: list[Pick], src_w: int, src_h: int) -> int:
    return sum(tier_tokens(p.tier, src_w, src_h) for p in picks)
