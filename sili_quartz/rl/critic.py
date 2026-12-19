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

EMA = 0.99  # running statistics, one step per transition (~100 transitions)
SWAP_AFTER = 50  # transitions before the live head may replace the kept one (the statistics settle first)


class RunningNorm:
    """Running mean and variance, one EMA step per value, each value normalized against the statistics
    before its own update: one call with N values gives the same outputs and state as N calls of one."""

    def __init__(self):
        self.mean, self.var = 0.0, 1.0

    def __call__(self, vals: dict[int, float], clip: float = 3.0) -> dict[int, float]:
        out = {}
        for k, v in vals.items():
            out[k] = max(-clip, min(clip, (v - self.mean) / (self.var ** 0.5 + 1e-6)))
            self.mean = EMA * self.mean + (1 - EMA) * v
            self.var = EMA * self.var + (1 - EMA) * (v - self.mean) ** 2
        return out


class _EV:
    """Running explained variance of TD targets: 1 - E[td^2] / Var(target)."""

    def __init__(self):
        self.m1 = self.m2 = self.err = None

    def update(self, targets: torch.Tensor, td: torch.Tensor) -> None:
        """One EMA step per transition (chunk-invariant, as RunningNorm)."""
        for t, e in zip(targets.detach().reshape(-1).tolist(), td.detach().reshape(-1).tolist()):
            if self.m1 is None:
                self.m1, self.m2, self.err = t, t * t, e * e
            else:
                self.m1 = EMA * self.m1 + (1 - EMA) * t
                self.m2 = EMA * self.m2 + (1 - EMA) * t * t
                self.err = EMA * self.err + (1 - EMA) * e * e

    @property
    def value(self) -> float:
        if self.m1 is None:
            return 0.0
        var = self.m2 - self.m1 ** 2
        return 1.0 - self.err / var if var > 1e-12 else 0.0


class WarmCritic(nn.Module):
    def __init__(self, in_dim: int, heads: list[str], gamma: float = 0.9, gammas: dict[str, float] | None = None):
        """gammas: a discount per head (default: gamma for every head), e.g. a longer horizon for a reward
        whose payoff comes later than its cost (learning progress: bend_proofs/learning_progress)."""
        super().__init__()
        self.heads, self.gamma = heads, gamma
        self.gammas = {h: (gammas or {}).get(h, gamma) for h in heads}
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
        seen: set[int] = set()
        for j, h in enumerate(self.heads):
            r = rewards.get(h) or {}
            ks = sorted(k for k in r if k + 1 < len(c_in))
            if not ks:
                continue
            rk = torch.tensor([r[k] for k in ks], device=c_in.device, dtype=v.dtype)
            idx, nxt = torch.tensor(ks, device=c_in.device), torch.tensor(ks, device=c_in.device) + 1
            t_live = rk + self.gammas[h] * v[nxt, j].detach()
            td_live = t_live - v[idx, j]
            losses.append(td_live.pow(2).mean())
            t_best = rk + self.gammas[h] * vb[nxt, j]
            td_best = t_best - vb[idx, j]
            betas = []
            for q in range(len(ks)):  # transition by transition: beta before the transition's own update
                betas.append(self.beta(h))
                self.ev_live[h].update(t_live[q:q + 1], td_live[q:q + 1])
                self.ev_best[h].update(t_best[q:q + 1], td_best[q:q + 1])
            a_td = self.norm_td[h]({k: float(x) for k, x in zip(ks, td_best)})
            a_r = self.norm_r[h]({k: r[k] for k in ks})
            for q, k in enumerate(ks):
                adv[k] = adv.get(k, 0.0) + betas[q] * a_td[k] + (1 - betas[q]) * a_r[k]
            seen.update(ks)
            info[h] = {"ev_live": round(self.ev_live[h].value, 4), "ev_best": round(self.ev_best[h].value, 4),
                       "beta": round(self.beta(h), 4), "reward": round(float(rk.mean()), 4)}
        self.steps += len(seen)  # transitions, not calls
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

    def step_one(self, state: torch.Tensor, rewards: dict[str, float], next_state: torch.Tensor):
        """ONLINE: one transition, one backward. state, next_state: (in_dim,) detached; rewards: {head: reward}.
        The same as step() on the two-row stack; returns (loss, advantage, info)."""
        loss, adv, info = self.step(torch.stack([state, next_state]),
                                    {h: {0: float(r)} for h, r in rewards.items() if h in self.heads})
        return loss, adv.get(0), info
