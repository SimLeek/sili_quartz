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
