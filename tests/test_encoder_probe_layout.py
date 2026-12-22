import importlib.util
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "encoder_probe", Path(__file__).resolve().parents[1] / "tools" / "probes" / "encoder_probe.py")
ep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep)


def shuffled_regions(frames, perm):
    r = frames.reshape(*frames.shape[:2], 4, 16, 4, 16, 3).transpose(0, 1, 2, 4, 3, 5, 6)
    r = r.reshape(*frames.shape[:2], 16, 16, 16, 3)[:, :, perm]
    return r.reshape(*frames.shape[:2], 4, 4, 16, 16, 3).transpose(0, 1, 2, 4, 3, 5, 6).reshape(frames.shape)


def test_pixel_summaries_sizes_and_layout():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, (2, 3, 64, 64, 3), dtype=np.uint8)
    moved = shuffled_regions(frames, rng.permutation(16))
    assert ep.pixel_features(frames, "frame8").shape == (2, 192)
    assert ep.pixel_features(frames, "grid32").shape == (2, 3072)
    nl = ep.pixel_features(frames, "no_layout")
    assert nl.shape == (2, 192)
    # no layout: moving the 16 x 16 regions around changes nothing; with layout it does
    assert torch.allclose(nl, ep.pixel_features(moved, "no_layout"), atol=1e-5)
    assert not torch.allclose(ep.pixel_features(frames, "grid32"), ep.pixel_features(moved, "grid32"))
