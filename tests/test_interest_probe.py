"""tools/probes/interest_probe.py estimators and the self-predictor's layer groups and noise floor (PR #8
review, 2026-12-13)."""

import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))

from interest_probe import h_and_e, profile  # noqa: E402

from sili_quartz.energy.controllers import ProgressMeter  # noqa: E402
from sili_quartz.rl.actor_objective import SelfPredictor, layer_group_bounds  # noqa: E402


def _noisy_loop(n, pattern=(0, 1, 2, 3), flip=0.03, seed=0):
    rng = random.Random(seed)
    syms = sorted(set(pattern))
    return [pattern[i % len(pattern)] if rng.random() > flip else rng.choice(syms) for i in range(n)]


def test_segment_separators_inflated_h_per_segment_counting_does_not():
    segs = [[0] * 40 for _ in range(6)]  # a constant process: h = 0
    joined = []
    for i, s in enumerate(segs):
        joined += s + [f"|{i}"]
    h_old, _ = h_and_e(joined)
    assert h_old > 0.1  # the old being view: separator pairs make a constant look surprising
    pf = profile(segs, K=3)
    assert pf["h"][1] == 0.0 and pf["h"][3] == 0.0


def test_noisy_loop_passes_the_lag1_quadrant_but_is_near_deterministic_at_depth_k():
    seq = _noisy_loop(4000)
    h1, e1 = h_and_e(seq)
    assert h1 > 0.1 and e1 > 0.5  # "interesting" under h > 0, E > 0 at lag 1
    pf = profile([seq], K=4)
    assert pf["h"][4] / pf["h_iid"] < 0.25  # but h(K) is near 0 next to an iid process's: a loop


def test_a_loop_hidden_at_lag1_shows_in_the_profile():
    seq = _noisy_loop(4000, pattern=(0, 0, 1, 1))  # noise to an order-1 predictor
    _, e1 = h_and_e(seq)
    assert abs(e1) < 0.05  # lag 1 sees no structure
    pf = profile([seq], K=4)
    assert pf["h"][1] / pf["h_iid"] >= 0.25 > pf["h"][4] / pf["h_iid"]  # depth 2+ does
    assert pf["E"] - pf["E_iid"] > 0.5


def test_iid_noise_profile_stays_at_the_iid_level():
    rng = random.Random(1)
    seq = [rng.randrange(4) for _ in range(4000)]
    pf = profile([seq], K=4)
    assert abs(pf["h"][4] / pf["h_iid"] - 1.0) < 0.05
    assert abs(pf["E"] - pf["E_iid"]) < 0.05


def test_markov_chain_profile_is_flat():
    rng = random.Random(2)
    seq, x = [], 0
    for _ in range(6000):
        x = x if rng.random() < 0.8 else 1 - x
        seq.append(x)
    pf = profile([seq], K=4)
    assert abs(pf["h"][4] - pf["h"][1]) < 0.03  # order 1: nothing more to learn from deeper history
    assert pf["E"] - pf["E_iid"] > 0.1


def test_layer_groups_cover_every_layer():
    for n, g in ((24, 8), (28, 8), (30, 7), (8, 8)):
        b = layer_group_bounds(n, g)
        assert b[0] == 0 and b[-1] == n and all(b[i] < b[i + 1] for i in range(g))
    assert layer_group_bounds(24, 8) == list(range(0, 25, 3))  # unchanged where it divides (our runs)


def test_self_predictor_reads_the_top_layers():
    sp = SelfPredictor(d_model=16, n_layers=28, groups=8, dim=4)
    hs = [torch.zeros(1, 2, 16) for _ in range(29)]
    hs[28][0, 1] = 1.0  # only the last layer is active
    assert sp.state(hs, 1).abs().sum() > 0  # 28 // 8 = 3 per group read layers 0-23 only: this was 0


def test_progress_settles_to_noise_at_the_linear_floor():
    """On a stationary process the predictor learns, then its error sits at a floor (noise the linear map
    cannot remove): progress is large while learning and ~0 after, not a steady false gain."""
    torch.manual_seed(0)
    d = 16
    A = torch.linalg.qr(torch.randn(d, d))[0] * 0.9
    sp = SelfPredictor(d_model=d, n_layers=8, groups=8, dim=d, seed=0)  # dim = d: no averaging (not this test's subject)
    meter = ProgressMeter(windows=(10,))
    x = torch.randn(d)
    prog = []
    for t in range(4000):
        x_next = A @ x + 0.3 * torch.randn(d)
        hs_a = [x.view(1, 1, d)] * 9
        hs_b = [x_next.view(1, 1, d)] * 9
        meter.update(sp.step(hs_a, 0, hs_b, 0))
        prog.append(meter.progress(10))
        x = x_next
    early = sum(prog[20:520]) / 500
    late = prog[2000:]
    late_mean = sum(late) / len(late)
    late_sd = (sum((p - late_mean) ** 2 for p in late) / len(late)) ** 0.5
    assert early > 0
    assert abs(late_mean) < 0.1 * late_sd  # at the floor: mean progress is a small fraction of its noise
    assert abs(late_mean) < 0.05 * early
