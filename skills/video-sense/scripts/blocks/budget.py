import math

from .params import MAX_TOKENS_PER_IMAGE, TIER_W


def tokens(w: int, h: int) -> int:
    return math.ceil(w / 28) * math.ceil(h / 28)


def tier_size(tier: str, src_w: int, src_h: int) -> tuple[int, int]:
    """Output size for a tier. Portrait sources cap the long side at the tier width."""
    w = TIER_W[tier]
    if src_h > src_w:
        h = w
        w = max(2, round(w * src_w / src_h / 2) * 2)
    else:
        h = max(2, round(w * src_h / src_w / 2) * 2)
    while tokens(w, h) > MAX_TOKENS_PER_IMAGE:
        w, h = int(w * 0.95) // 2 * 2, int(h * 0.95) // 2 * 2
    return w, h


def tier_tokens(tier: str, src_w: int, src_h: int) -> int:
    return tokens(*tier_size(tier, src_w, src_h))
