import random

from blocks.budget import tier_size, tier_tokens, tokens
from blocks.pack import pack
from blocks.types import Pick, Plan


def test_token_math():
    assert [tier_tokens(t, 1920, 1080) for t in "SML"] == [112, 209, 777]
    assert tier_tokens("L", 1080, 1920) == 777            # portrait caps the long side
    assert tier_size("L", 1080, 1920)[1] == 1024
    assert tokens(1024, 576) == 777


def test_default_budget_two_l_six_m():
    picks = [Pick(t=float(i * 10), event=i, tier="L" if i < 2 else "M", role="primary", why="x", score=10 - i) for i in range(8)]
    kept, notes = pack(picks, Plan(intent="locate", budget_tokens=3000), 1920, 1080)
    assert sum(tier_tokens(p.tier, 1920, 1080) for p in kept) == 2 * 777 + 6 * 209 == 2808
    assert not notes


def test_property_budget_and_max_l():
    rnd = random.Random(0)
    for _ in range(1000):
        n = rnd.randint(1, 20)
        picks = [Pick(t=round(rnd.uniform(0, 300), 1), event=0, tier=rnd.choice("SML"),
                      role=rnd.choice(["anchor", "primary", "context", "coverage", "zoom"]), why="", score=rnd.random()) for _ in range(n)]
        budget = rnd.choice([200, 500, 1000, 3000, 8000])
        detail = rnd.choice(["normal", "high"])
        kept, notes = pack(picks, Plan(intent="locate", budget_tokens=budget, detail=detail), 1920, 1080)
        used = sum(tier_tokens(p.tier, 1920, 1080) for p in kept)
        assert len(kept) >= 1
        assert used <= budget or (len(kept) == 1 and "budget below one frame" in notes)
        assert sum(p.tier == "L" for p in kept) <= (4 if detail == "high" else 2)
        assert [p.t for p in kept] == sorted(p.t for p in kept)
        assert all(b.t - a.t >= 0.5 for a, b in zip(kept, kept[1:]))


def test_coverage_dropped_before_primary():
    picks = [Pick(t=1.0, event=0, tier="M", role="coverage", why="", score=99),
             Pick(t=50.0, event=1, tier="M", role="primary", why="", score=1)]
    kept, _ = pack(picks, Plan(intent="locate", budget_tokens=250), 1920, 1080)
    assert [p.role for p in kept] == ["primary"]
