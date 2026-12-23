"""Every tunable number lives here (spec §5.10). ★ = affects the index (see INDEX_PARAMS)."""
THUMB_W = 320              # ★
DENSE_FPS = 1.0            # ★
PATCH_PX = 16              # ★ patch side on the thumbnail, for the redundancy filter
PATCH_DIFF_THR = 8.0       # ★ a frame is kept if any patch mean moves more than this (0-255)
MAX_CANDS = 600            # ★
SEG_WIN = 3                # ★
SEG_K_MAD = 3.0            # ★
SEG_MIN_LEN_S = 2.0        # ★
SEG_HARD_D = 0.25          # ★ embedding change that is always a boundary
SEG_MIN_D = 0.02           # ★ floor on the change threshold (flat videos)
SEG_MAX_LEN_S = 60.0       # ★
RETURN_COS = 0.92          # ★
REPS_PER_EVENT = 3         # ★ (1 if event < 3 s, 2 if < 8 s)
REPS_SHORT_S = 3.0         # ★
REPS_MID_S = 8.0           # ★
FALLBACK_EVENT_S = 10.0    # ★ fixed windows when the fast model is missing

BOOST_WIN_S = 3.0
BOOST_WEIGHT = 2.0
MMR_LAMBDA = 0.7
COVER_RESERVE = 0.25
PEAK_TIE = 0.10
Z_MIN_SCALE = 0.01         # cosine noise floor for the robust z (tiny event counts / flat pools)
Z_CONF_HIGH = 4.0
Z_CONF_LOW = 2.5
Z_COUNT = 2.5
MERGE_GAP_S = 2.0
RECENCY_W = 0.5
ZOOM_HALF_S = 5.0
ZOOM_N = 6
TIER_W = {"S": 384, "M": 512, "L": 1024}
MAX_L = 2
MAX_L_HIGH = 4
DEFAULT_BUDGET = 3000
MAX_TOKENS_PER_IMAGE = 1568
PICK_DEDUP_S = 0.5
FILL_GAP_S = 2.5           # at least one frame per this many seconds, budget permitting
FILL_MAX = 20              # ... but never top up beyond this many frames

INDEX_PARAMS = [
    "THUMB_W", "DENSE_FPS", "PATCH_PX", "PATCH_DIFF_THR", "MAX_CANDS", "SEG_WIN", "SEG_K_MAD",
    "SEG_MIN_LEN_S", "SEG_MIN_D", "SEG_HARD_D", "SEG_MAX_LEN_S", "RETURN_COS", "REPS_PER_EVENT", "REPS_SHORT_S", "REPS_MID_S",
    "FALLBACK_EVENT_S",
]


def _apply_overrides() -> None:
    """VIDEO_SENSE_PARAMS is a JSON object such as {"FILL_GAP_S": 1.5, "TIER_W_S": 448} (the GUI sets it per run).
    It is applied on import, before other modules copy these names. Unknown names and non-numbers are ignored."""
    import json
    import os
    try:
        raw = json.loads(os.environ.get("VIDEO_SENSE_PARAMS") or "{}")
        items = list(raw.items())
    except (ValueError, AttributeError):
        return
    g = globals()
    for name, value in items:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if name.startswith("TIER_W_") and name[7:] in TIER_W:
            TIER_W[name[7:]] = int(value)
        elif name.isupper() and type(g.get(name)) in (int, float):
            g[name] = type(g[name])(value)


_apply_overrides()


def params_hash() -> str:
    import hashlib
    g = globals()
    return hashlib.sha1(repr([(k, g[k]) for k in INDEX_PARAMS]).encode()).hexdigest()[:12]
