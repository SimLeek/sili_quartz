import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location(
    "retained_info", Path(__file__).resolve().parents[1] / "tools" / "probes" / "retained_info.py")
ri = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ri)


def test_ridge_r2_is_one_for_a_linear_copy_and_zero_for_noise():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4000, 8, generator=g, dtype=torch.float64)
    m = torch.randn(8, 5, generator=g, dtype=torch.float64)
    full = ri.ridge_r2(z[:3000], z[:3000] @ m, z[3000:], z[3000:] @ m, lam=1e-9)
    assert full["raw"] > 0.999 and full["standardized"] > 0.999
    y = torch.randn(4000, 5, generator=g, dtype=torch.float64)
    none = ri.ridge_r2(z[:3000], y[:3000], z[3000:], y[3000:])
    assert abs(none["raw"]) < 0.02 and abs(none["standardized"]) < 0.02


def test_region_pixels_order_matches_the_merged_grid():
    s = ri.EncoderSpec()
    clips = torch.zeros(1, 3, 3, 64, 64, dtype=torch.float64)
    clips[:, :, :, 16:32, 48:64] = 1.0  # merged-grid row 1, column 3
    p = ri.region_pixels(clips, s)
    assert p.shape == (2 * 16, 2 * 3 * 16 * 16)
    lit = (p.sum(1) > 0).nonzero().flatten().tolist()
    assert lit == [1 * 4 + 3, 16 + 1 * 4 + 3]  # the same region in both windows


def test_detail_and_change_targets():
    s = ri.EncoderSpec()
    flat = torch.ones(3, 2 * 3 * 16 * 16, dtype=torch.float64)  # a flat, still region
    t = ri.targets(flat, s)
    assert t["detail"].abs().max() == 0 and t["change"].abs().max() == 0
    assert t["detail"].shape == (3, 2 * 3 * 16 * 16) and t["change"].shape == (3, 3 * 16 * 16)
