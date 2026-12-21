import importlib.util
from pathlib import Path


def _sim():
    p = Path(__file__).resolve().parents[1] / "tools" / "sims" / "setpoint_lr.py"
    spec = importlib.util.spec_from_file_location("setpoint_lr", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cfg(**kw):
    c = {"lr": 3e-3, "rt": 0.03, "head": 0.0, "mode": "adam", "seed": 0, "steps": 230, "batch": 64}
    c.update(kw)
    return c


def test_no_setpoint_means_no_setpoint_share():
    m = _sim()
    out = m.run(_cfg(rt=0.0))
    assert out["rho1"] == 0.0 and out["rho2"] == 0.0
    assert 0.0 <= out["rare2"] <= 1.0 and out["width1"] > 1.0 and out["dz1"] > 0.0


def test_headless_layer_follows_the_setpoint():
    """Layer 2 gets no task gradient at head 0: the setpoint's share of its weights' gradient is
    above layer 1's, which the task trains. (Not near 1: the KLs and the wake gradient still reach
    layer 2, ~0.2 at this r x T.)"""
    m = _sim()
    out = m.run(_cfg())
    assert out["rho2"] > out["rho1"]


def test_split_mode_runs_and_differs_from_adam():
    m = _sim()
    a, s = m.run(_cfg()), m.run(_cfg(mode="split"))
    assert a["dz2"] != s["dz2"]


def test_bias_mode_moves_only_the_offsets():
    """bias mode: the setpoint error never reaches the weights (rho stays 0) and runs without a
    second backward; with r x T = 0 it is the same run as adam."""
    m = _sim()
    b = m.run(_cfg(mode="bias"))
    assert b["rho1"] == 0.0 and b["rho2"] == 0.0
    assert m.run(_cfg(mode="bias", rt=0.0)) == {**m.run(_cfg(rt=0.0)), "mode": "bias"}


def test_local_mode_trains_weights_without_a_second_backward():
    """local mode: the setpoint moves the weights (the run differs from bias mode, which only moves
    offsets) through its closed-form own-layer gradient; rho is not measured (no backward)."""
    m = _sim()
    loc, b = m.run(_cfg(mode="local")), m.run(_cfg(mode="bias"))
    assert loc["rho2"] == 0.0 and loc["width2"] != b["width2"]


def test_cauchy_step_is_the_line_minimum_and_scale_free():
    """For a linear deviation dev = d0 + a (x . w) the kappa = 1 step lands on the minimum of the
    setpoint error along the gradient; r cancels; scaling a by c scales the step by 1/c."""
    import torch

    m = _sim()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 6, generator=g)
    a = torch.randn(50, 3, generator=g)
    w = torch.randn(3, 6, generator=g)
    d0 = torch.randn(50, 3, generator=g)

    def loss(w_):
        return (0.5 * (d0 + a * (x @ w_.T)).pow(2)).sum()

    dev = d0 + a * (x @ w.T)
    step = m.cauchy_step(x, dev, a, 1e-3, 1.0)
    for t in (0.9, 1.1):  # along the same direction, the full step is the lowest point
        assert loss(w - step) < loss(w - t * step)
    assert torch.allclose(m.cauchy_step(x, dev, a, 1.0, 1.0), step, rtol=1e-4)
    assert torch.allclose(m.cauchy_step(x, dev, 10 * a, 1e-3, 1.0), 10 * step / 100, rtol=1e-4)  # dev fixed: g x10, ghg x100


def test_capped_add_bounds_the_setpoint_share():
    """CappedAdd: a setpoint gradient 10x the incoming one is scaled to equal it (share 1/2); a small
    one passes unchanged; the recorded share is the uncapped one."""
    import torch
    m = _sim()
    g = torch.ones(4, 3)
    for big, want_share in ((10.0, 10 / 11), (0.1, 0.1 / 1.1)):
        x = torch.zeros(4, 3, requires_grad=True)
        rec = []
        m.CappedAdd.apply(x, big * torch.ones(4, 3), 0.5, rec).backward(g)
        added = x.grad - g
        assert abs(rec[0] - want_share) < 1e-6
        assert torch.allclose(added.norm(), min(big, 1.0) * g.norm())


def test_capped_mode_runs_and_reports_activation_share():
    m = _sim()
    out = m.run(_cfg(mode="adam_cap"))
    assert 0.0 < out["rho2"] <= 1.0 and out["fvu"] < 5


def test_trust_mode_bounds_the_step():
    """adam_trust at a large lr: the measured per-step dz / std z stays near the trust value (the
    probe set differs from the batch the trust is computed on, so not exactly), plain adam's does not."""
    m = _sim()
    a = m.run(_cfg(lr=0.1, mode="adam"))
    t = m.run(_cfg(lr=0.1, mode="adam_trust", trust=0.02))
    assert t["dz2"] < 0.05 < a["dz2"] or t["dz2"] < a["dz2"] / 2
