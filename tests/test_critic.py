"""WarmCritic (sili_quartz/rl/critic.py): warm-up by explained variance, kept best version, two heads."""

import torch

from sili_quartz.rl.critic import SWAP_AFTER, WarmCritic


def _batch(g, w, turns=6, d=8):
    x = torch.randn(turns, d, generator=g)
    r = (x @ w).tolist()  # a reward the critic can learn from the state
    return x, {k: r[k] for k in range(turns - 1)}


def test_untrained_critic_has_no_say():
    torch.manual_seed(0)
    c = WarmCritic(8, ["energy"], gamma=0.0)
    g = torch.Generator().manual_seed(1)
    x, r = _batch(g, torch.randn(8, generator=g))
    _, adv, info = c.step(x, {"energy": r})
    assert info["energy"]["beta"] == 0.0  # the kept copy explains nothing yet
    # beta 0: the advantage is the reward against its running mean, normalized
    order = sorted(r, key=r.get)
    assert sorted(adv, key=adv.get) == order


def test_a_learnable_reward_swaps_the_critic_in():
    torch.manual_seed(0)
    c = WarmCritic(8, ["energy"], gamma=0.0)
    opt = torch.optim.Adam(c.live.parameters(), lr=3e-2)
    g = torch.Generator().manual_seed(2)
    w = torch.randn(8, generator=g)
    swapped = False
    for _ in range(SWAP_AFTER + 300):
        x, r = _batch(g, w)
        loss, _, info = c.step(x, {"energy": r})
        opt.zero_grad()
        loss.backward()
        opt.step()
        swapped |= info["energy"].get("swapped", False)
    assert swapped and info["energy"]["ev_best"] > 0.8 and info["energy"]["beta"] > 0.8


def test_two_heads_add_their_advantages():
    torch.manual_seed(0)
    one = WarmCritic(8, ["energy"], gamma=0.0)
    two = WarmCritic(8, ["energy", "pred"], gamma=0.0)
    g = torch.Generator().manual_seed(3)
    x, r = _batch(g, torch.randn(8, generator=g))
    _, a1, _ = one.step(x, {"energy": r})
    _, a2, info = two.step(x, {"energy": r, "pred": {k: -v for k, v in r.items()}})
    assert set(info) == {"energy", "pred"}
    assert all(abs(a2[k]) < abs(a1[k]) + 1e-9 for k in a1)  # an opposite second reward cancels the first


def test_running_norm_is_chunk_invariant():
    """One call with N values = N calls of one: outputs and state (the old one-step-per-call EMA was not)."""
    from sili_quartz.rl.critic import RunningNorm

    vals = [0.5, -0.3, 1.2, 0.0, -1.1, 0.7]
    one, many = RunningNorm(), RunningNorm()
    out_one = one(dict(enumerate(vals)))
    out_many = {}
    for k, v in enumerate(vals):
        out_many.update(many({k: v}))
    assert all(abs(out_one[k] - out_many[k]) < 1e-12 for k in out_one)
    assert abs(one.mean - many.mean) < 1e-12 and abs(one.var - many.var) < 1e-12


def test_explained_variance_is_chunk_invariant():
    from sili_quartz.rl.critic import _EV

    targets, td = torch.tensor([1.0, 1.0, 1.0, 1.0, 100.0]), torch.tensor([0.1, -0.2, 0.3, 0.0, 5.0])
    a, b = _EV(), _EV()
    a.update(targets, td)
    for t, e in zip(targets, td):
        b.update(t[None], e[None])
    assert all(abs(getattr(a, f) - getattr(b, f)) < 1e-9 for f in ("m1", "m2", "err"))


def test_a_window_and_its_transitions_one_by_one_agree():
    """step() on a window and step_one() per transition: the same advantages, statistics and step count."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(4)
    x, r = _batch(g, torch.randn(8, generator=g))
    win = WarmCritic(8, ["energy"], gamma=0.5)
    one = WarmCritic(8, ["energy"], gamma=0.5)
    one.load_state_dict(win.state_dict())
    _, adv_win, _ = win.step(x, {"energy": r})
    adv_one = {k: one.step_one(x[k], {"energy": r[k]}, x[k + 1])[1] for k in sorted(r)}
    assert all(abs(adv_win[k] - adv_one[k]) < 1e-6 for k in r)
    assert win.steps == one.steps == len(r)
    assert abs(win.ev_best["energy"].err - one.ev_best["energy"].err) < 1e-9
    assert abs(win.norm_r["energy"].mean - one.norm_r["energy"].mean) < 1e-12


def test_step_one_trains_the_live_head():
    torch.manual_seed(0)
    c = WarmCritic(8, ["energy", "pred"])
    loss, adv, _ = c.step_one(torch.randn(8), {"energy": 0.5, "pred": -0.1}, torch.randn(8))
    loss.backward()
    assert isinstance(adv, float) and c.live.weight.grad is not None
