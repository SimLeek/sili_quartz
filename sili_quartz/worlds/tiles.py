"""Many game screens as one image, for displayarray."""

from __future__ import annotations

import math

import numpy as np


def tile(frames: np.ndarray, scale: int = 2) -> np.ndarray:
    """(n, H, W, 3) uint8 RGB -> one BGR image, the screens in a near-square grid with 1-pixel white borders."""
    n, h, w, _ = frames.shape
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))
    big = np.kron(frames, np.ones((1, scale, scale, 1), np.uint8))
    hh, ww = h * scale, w * scale
    out = np.full((rows * (hh + 1) + 1, cols * (ww + 1) + 1, 3), 255, np.uint8)
    for i in range(n):
        r, c = divmod(i, cols)
        out[1 + r * (hh + 1):1 + r * (hh + 1) + hh, 1 + c * (ww + 1):1 + c * (ww + 1) + ww] = big[i]
    return out[..., ::-1]
