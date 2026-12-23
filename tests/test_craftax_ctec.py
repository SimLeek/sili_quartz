import importlib.util
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "craftax_ctec", Path(__file__).resolve().parents[1] / "examples" / "craftax_ctec.py")
ctec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ctec)


def test_positives_stay_in_the_life_and_rollout():
    dones = torch.zeros(10, 3)
    dones[4, 0] = 1  # world 0's life ends at step 4
    idx = ctec.sample_futures(dones, 0.9, torch.Generator().manual_seed(0))
    t = torch.arange(10)[:, None]
    assert (idx >= t).all() and (idx <= 9).all()
    assert (idx[:5, 0] <= 4).all() and (idx[5:, 0] >= 5).all()


def test_mc_reward_ignores_other_lives():
    torch.manual_seed(0)
    critic = ctec.TemporalCritic(6, 3, hidden=8, layers=1, dim=4)
    obs, act = torch.randn(6, 1, 6), torch.randint(0, 3, (6, 1))
    dones = torch.zeros(6, 1)
    dones[2, 0] = 1
    r = ctec.mc_reward(critic, obs, act, dones, 0.3)
    obs2 = obs.clone()
    obs2[3:] = torch.randn(3, 1, 6)  # a different next life changes nothing before the death
    r2 = ctec.mc_reward(critic, obs2, act, dones, 0.3)
    assert torch.allclose(r[:3], r2[:3]) and r[2, 0] == 0 and r[5, 0] == 0
