"""Clips of consecutive frames from a prepared video split (tools/data/ucf101_prep.py), or a synthetic
moving-shapes stream for tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class VideoSplit:
    """frames: (total, size, size, 3) uint8 memmap; clips: per clip its class and frame range."""

    def __init__(self, u8: Path, index: Path):
        meta = json.loads(Path(index).read_text())
        self.size = meta["size"]
        self.clips = meta["clips"]
        self.frames = np.memmap(u8, np.uint8, "r", shape=(meta["frames"], self.size, self.size, 3))

    def sample(self, batch: int, length: int, rng: np.random.Generator, device) -> Tensor:
        """(batch, length, 3, size, size) in [-1, 1], each a random stretch of a random clip long enough."""
        out = np.empty((batch, length, self.size, self.size, 3), np.uint8)
        for i in range(batch):
            while True:
                c = self.clips[int(rng.integers(len(self.clips)))]
                if c["n"] >= length:
                    break
            s = c["start"] + int(rng.integers(c["n"] - length + 1))
            out[i] = self.frames[s:s + length]
        x = torch.from_numpy(out).to(device).permute(0, 1, 4, 2, 3).float()
        return x / 127.5 - 1.0


def moving_squares(batch: int, length: int, size: int, rng: np.random.Generator, device) -> Tensor:
    """Synthetic clips: one coloured square per clip moving at a constant velocity on a dark background
    (bouncing off the edges). (batch, length, 3, size, size) in [-1, 1]."""
    out = np.full((batch, length, 3, size, size), -0.8, np.float32)
    for i in range(batch):
        side = int(rng.integers(size // 8, size // 3))
        pos = rng.uniform(0, size - side, 2)
        vel = rng.uniform(-3, 3, 2)
        col = rng.uniform(-0.2, 1.0, 3)
        for t in range(length):
            y, x = int(pos[0]), int(pos[1])
            out[i, t, :, y:y + side, x:x + side] = col[:, None, None]
            pos += vel
            for d in range(2):
                if pos[d] < 0 or pos[d] > size - side:
                    vel[d] = -vel[d]
                    pos[d] = min(max(pos[d], 0), size - side)
    return torch.from_numpy(out).to(device)
