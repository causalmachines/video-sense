from __future__ import annotations

import numpy as np

from . import models


def embed_images(rep_thumbs: list[str], model: str) -> np.ndarray | None:
    m = models.load(model)
    if m is None:
        return None
    try:
        return models.embed_images_with(m, "vision", rep_thumbs)
    except Exception as e:  # noqa: BLE001
        models._log(f"semantic image embedding failed: {e}")
        return None


def embed_texts(probes: list[str], model: str) -> np.ndarray | None:
    m = models.load(model)
    if m is None or not probes:
        return None
    try:
        return models.embed_texts_with(m, probes)
    except Exception as e:  # noqa: BLE001
        models._log(f"semantic text embedding failed: {e}")
        return None
