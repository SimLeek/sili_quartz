"""A value critic that only steers the actor once it beats the plain baseline (TODO_intrinsic_rl.md,
"Fix the critic", c), with one head per reward (b: energy, and the predictor's skill).

- Warm-up: every head trains from the first step (TD toward r + gamma V(next)), but the advantage
  the actor gets is a blend, beta * (the critic's TD error) + (1 - beta) * (the reward against its
  running mean), each normalized on its own. beta = the explained variance of the kept critic,
  1 - E[td^2] / Var(target), clamped to [0, 1]: a critic that explains none of the return's
  variance gets no say, one that explains it all gets all of it. Nothing to tune.
- Best version: the live head keeps training; its weights replace the kept copy (the one whose TD
  errors steer the actor) only when its running explained variance is higher.
- Heads: one per reward, each with its own targets, statistics, beta and normalization; their
  advantages are added, so both rewards train the actor.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

EMA = 0.99  # running statistics over steps (~100 steps)
SWAP_AFTER = 50  # steps before the live head may replace the kept one (the statistics settle first)


class RunningNorm:
    def __init__(self):
        self.mean, self.var = 0.0, 1.0

    def __call__(self, vals: dict[int, float], clip: float = 3.0) -> dict[int, float]:
        if not vals:
            return {}
        m = sum(vals.values()) / len(vals)
        self.mean = EMA * self.mean + (1 - EMA) * m
        self.var = EMA * self.var + (1 - EMA) * sum((v - self.mean) ** 2 for v in vals.values()) / len(vals)
        return {k: max(-clip, min(clip, (v - self.mean) / (self.var ** 0.5 + 1e-6))) for k, v in vals.items()}


class _EV:
    """Running explained variance of TD targets: 1 - E[td^2] / Var(target)."""

    def __init__(self):
        self.m1 = self.m2 = self.err = None

    def update(self, targets: torch.Tensor, td: torch.Tensor) -> None:
        a, b, e = float(targets.mean()), float(targets.pow(2).mean()), float(td.pow(2).mean())
        if self.m1 is None:
            self.m1, self.m2, self.err = a, b, e
        else:
            self.m1 = EMA * self.m1 + (1 - EMA) * a
            self.m2 = EMA * self.m2 + (1 - EMA) * b
            self.err = EMA * self.err + (1 - EMA) * e

    @property
    def value(self) -> float:
        if self.m1 is None:
            return 0.0
        var = self.m2 - self.m1 ** 2
        return 1.0 - self.err / var if var > 1e-12 else 0.0


class WarmCritic(nn.Module):
    def __init__(self, in_dim: int, heads: list[str], gamma: float = 0.9):
        super().__init__()
        self.heads, self.gamma = heads, gamma
        self.live = nn.Linear(in_dim, len(heads))
        self.best = copy.deepcopy(self.live).requires_grad_(False)
        self.ev_live = {h: _EV() for h in heads}
        self.ev_best = {h: _EV() for h in heads}
        self.norm_td = {h: RunningNorm() for h in heads}
        self.norm_r = {h: RunningNorm() for h in heads}
        self.steps = 0

    def beta(self, h: str) -> float:
        return min(1.0, max(0.0, self.ev_best[h].value))

    def step(self, c_in: torch.Tensor, rewards: dict[str, dict[int, float]]):
        """c_in: (turns, in_dim) detached states; rewards[head] = {turn: reward} for turns with a next
        state. Returns (critic loss, {turn: summed advantage}, info)."""
        v = self.live(c_in)
        with torch.no_grad():
            vb = self.best(c_in)
        losses, adv, info = [], {}, {}
        for j, h in enumerate(self.heads):
            r = rewards.get(h) or {}
            ks = sorted(k for k in r if k + 1 < len(c_in))
            if not ks:
                continue
            rk = torch.tensor([r[k] for k in ks], device=c_in.device, dtype=v.dtype)
            idx, nxt = torch.tensor(ks, device=c_in.device), torch.tensor(ks, device=c_in.device) + 1
            t_live = rk + self.gamma * v[nxt, j].detach()
            td_live = t_live - v[idx, j]
            losses.append(td_live.pow(2).mean())
            t_best = rk + self.gamma * vb[nxt, j]
            td_best = t_best - vb[idx, j]
            self.ev_live[h].update(t_live.detach(), td_live.detach())
            self.ev_best[h].update(t_best, td_best)
            b = self.beta(h)
            a_td = self.norm_td[h]({k: float(x) for k, x in zip(ks, td_best)})
            a_r = self.norm_r[h]({k: r[k] for k in ks})
            for k in ks:
                adv[k] = adv.get(k, 0.0) + b * a_td[k] + (1 - b) * a_r[k]
            info[h] = {"ev_live": round(self.ev_live[h].value, 4), "ev_best": round(self.ev_best[h].value, 4),
                       "beta": round(b, 4), "reward": round(float(rk.mean()), 4)}
        self.steps += 1
        if self.steps >= SWAP_AFTER:
            for j, h in enumerate(self.heads):
                if self.ev_live[h].value > self.ev_best[h].value:
                    with torch.no_grad():
                        self.best.weight[j].copy_(self.live.weight[j])
                        self.best.bias[j].copy_(self.live.bias[j])
                    self.ev_best[h] = copy.deepcopy(self.ev_live[h])
                    info.setdefault(h, {})["swapped"] = True
        loss = torch.stack(losses).sum() if losses else None
        return loss, adv, info
