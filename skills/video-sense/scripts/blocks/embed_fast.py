from __future__ import annotations

import numpy as np

from . import models


def embed_fast(thumbs: list[str]) -> np.ndarray | None:
    """(N, 576) L2-normalised float32, or None if the fast model is unavailable."""
    m = models.load("fast")
    if m is None:
        return None
    try:
        return models.embed_images_with(m, "model", thumbs)
    except Exception as e:  # noqa: BLE001
        models._log(f"fast embedding failed: {e}")
        return None
