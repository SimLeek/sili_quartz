"""Reward-free control runs for the Craftax agent: C-TeC (PPO-RNN on a temporal-contrastive intrinsic reward), or a
uniform policy (every action equally likely), in the same persistent worlds with the same coverage measures as examples/craftax_agent.py.
None ever trains on the game's reward (it is logged as "game_reward", for evaluation only). --method frozen_target swaps
C-TeC's reward for frozen-target novelty's (random network distillation, RND) (C-TeC's Craftax baseline; the same PPO-RNN learner): the
predictor's error on the observation each action led to, over its running standard deviation, the predictor
trained one step per PPO minibatch (Adam 3e-4); returns stop at a death as C-TeC's do. --critic columns merges
C-TeC's critic into the actor: phi and psi become linear heads on the actor's GRU output (ColumnHeads), the
contrastive loss is added to the PPO loss (weight --w-cl) and trains the shared trunk; the reward is read with
no gradient, from the GRU outputs recorded while acting.

    python examples/craftax_ctec.py --out runs/craftax_ctec [--uniform-policy] [--total-steps 1e6] [--device cuda:0]

C-TeC (Ahmed et al., ICLR 2026, "Temporal Representations for Exploration", github.com/FaisalAhmed0/c-tec) is the
best published reward-free explorer on Craftax-Classic we found (above RND, ICM, E3B and a random policy there).
Its Craftax script's helper modules are not in its repo, so the settings below follow the paper's appendix
(Table 6, Craftax) where the code could not be read:
- critic: phi(s, a) (flattened pixels + one-hot action) and psi(s_f) (flattened pixels), each an MLP
  1024-1024-1024 (SiLU) to 64, normalized to unit length; similarity -||phi - psi||_2 over a learned
  temperature; InfoNCE over the minibatch (each anchor's own future against the others'); Adam 3e-4, eps 1e-5,
  gradient norm clipped at 1; one step after each PPO minibatch step, on the same minibatch;
- positives: s_f = s_{t+d}, P(d) proportional to 0.3^d from d = 0 up to the end of the life or rollout;
- intrinsic reward (the paper's Monte Carlo form, no normalization constant): r_t = sum over later steps t + d
  in the same life and rollout of 0.3^(d-1) ||phi(s_t, a_t) - psi(s_{t+d})||_2, computed with the critic as it
  is before the update, divided by a running standard deviation of these rewards.

PPO-RNN is a torch port of Craftax_Baselines' ppo_rnn.py (Matthews et al. 2024, MIT), which C-TeC uses on
Craftax with the same settings, kept except the number of worlds (16 here, as the agent; 1024 there) and the
step budget (1M steps over all worlds, the Craftax-1M budget; the learning-rate anneal runs over them): a dense
layer (512, ReLU) on the flattened observation, a GRU (512) reset at each death, actor and critic heads of two
dense layers (512, ReLU) each; orthogonal init (gains sqrt 2 for the embedding, 2 for hidden layers, 0.01 actor
out, 1 critic out), biases 0; 64-step rollouts, 4 epochs of 8 minibatches (whole sequences, worlds split between
minibatches), lr 2e-4 annealed linearly to 0, Adam eps 1e-5, gradient norm clipped at 1, gamma 0.99, GAE lambda
0.8, clip 0.2, entropy 0.01, value 0.5, advantages normalized per minibatch. Both originals run on Craftax's
symbolic observation; here they get the same pixels as the agent (64 x 64 x 3, flattened, in [0, 1]).

Differences from the original's setting, shared with the agent: a death respawns the player in the same
world (the episode does not end; the GRU state, positives, rewards and GAE still treat it as a boundary),
there is no time limit, DO digs up saplings, and a respawn clears hostile mobs (sili_quartz/worlds/craftax.py).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sili_quartz.agent.agent import DECISION_S, StatePredictor, decoder_energy  # noqa: E402
from sili_quartz.energy.controllers import ENGAGEMENT_NEUTRAL, ProgressMeter, engagement  # noqa: E402
from sili_quartz.agent.hybrid import Carry  # noqa: E402
from sili_quartz.rl.actor_objective import Dual, EpisodicNovelty, participation_ratio  # noqa: E402
from sili_quartz.rl.ctec import infonce, sample_futures  # noqa: E402
from sili_quartz.rl.twitch import FrustrationBursts, Twitch  # noqa: E402
from sili_quartz.rl.ctec import mc_reward as ctec_mc  # noqa: E402
from sili_quartz.worlds.craftax import CraftaxWorlds  # noqa: E402
from sili_quartz.worlds.trap import TrappedWorlds  # noqa: E402


def _orth(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class TimeMajor(nn.Module):
    """`inner` run batch-major: (T, B, n) in and out, (B, T, n) inside, so an energy site on `inner` scans
    along time per world."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x.transpose(0, 1)).transpose(0, 1)


class ActorCriticRNN(nn.Module):
    """act: "relu" (as published) or "silu" (energy needs a smooth activation). init: "orthogonal" (as
    published) or "zero" (every weight 0; needs --energy to move)."""

    def __init__(self, obs_dim: int, n_actions: int, size: int = 512, act: str = "relu", init: str = "orthogonal",
                 layers: int = 1):
        super().__init__()
        A = nn.ReLU if act == "relu" else nn.SiLU
        self.size, self.n_layers = size, layers
        self.emb = _orth(nn.Linear(obs_dim, size), math.sqrt(2))
        self.emb_act = TimeMajor(A())
        self.gru = nn.GRUCell(size, size)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.xavier_normal_(self.gru.weight_ih)  # flax GRUCell: lecun-normal input, orthogonal recurrent
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        self.h_site = nn.Identity()  # the GRU state: an energy site (it feeds the heads and the next step)
        # --gru-layers: more GRUs stacked on the first (layer 0 keeps its names: older checkpoints load)
        self.gru_more = nn.ModuleList(nn.GRUCell(size, size) for _ in range(layers - 1))
        for g in self.gru_more:
            nn.init.orthogonal_(g.weight_hh)
            nn.init.xavier_normal_(g.weight_ih)
            nn.init.zeros_(g.bias_ih)
            nn.init.zeros_(g.bias_hh)
        self.h_site_more = nn.ModuleList(nn.Identity() for _ in range(layers - 1))
        self.actor = nn.Sequential(_orth(nn.Linear(size, size), 2.0), TimeMajor(A()), _orth(nn.Linear(size, size), 2.0),
                                   TimeMajor(A()), _orth(nn.Linear(size, n_actions), 0.01))
        self.critic = nn.Sequential(_orth(nn.Linear(size, size), 2.0), TimeMajor(A()), _orth(nn.Linear(size, size), 2.0),
                                    TimeMajor(A()), _orth(nn.Linear(size, 1), 1.0))
        if init == "zero":
            with torch.no_grad():
                for p in self.parameters():
                    p.zero_()

    def energy_sites(self) -> list[tuple[nn.Module, str, int]]:
        """Each weight's input after the observation: (module, kind, layer) as HybridDecoder.energy_sites()."""
        return [(self.emb_act.inner, "silu", 0), (self.h_site, "linear", 1),
                *[(s_, "linear", 1) for s_ in self.h_site_more],
                (self.actor[1].inner, "silu", 2), (self.actor[3].inner, "silu", 3),
                (self.critic[1].inner, "silu", 2), (self.critic[3].inner, "silu", 3)]

    def forward(self, obs: torch.Tensor, resets: torch.Tensor, h: torch.Tensor):
        """obs (T, B, D), resets (T, B) bool (a new life starts at this step), h (B, layers x size) ->
        logits (T, B, A), values (T, B), h after, the column y (T, B, size): the GRU outputs averaged over
        depth (one layer: its output). The policy and value read the top layer."""
        x = self.emb_act(self.emb(obs))
        cells, sites = [self.gru, *self.gru_more], [self.h_site, *self.h_site_more]
        hs = list(h.split(self.size, -1))
        tops, cols = [], []
        for t in range(x.shape[0]):
            inp = x[t]
            for l_, (cell, site) in enumerate(zip(cells, sites)):
                hl = torch.where(resets[t, :, None], torch.zeros_like(hs[l_]), hs[l_])
                hs[l_] = inp = site(cell(inp, hl))
            tops.append(inp)
            cols.append(inp if len(hs) == 1 else torch.stack(hs).mean(0))
        top, y = torch.stack(tops), torch.stack(cols)
        return self.actor(top), self.critic(top).squeeze(-1), torch.cat(hs, -1), y


def _pick(state, idx: torch.Tensor):
    """The core's state for the worlds idx: a GRU state's rows, a hybrid carry's selection, or None."""
    if state is None:
        return None
    return state[idx] if torch.is_tensor(state) else state.select(idx)


class HybridActorCritic(nn.Module):
    """--core hybrid: ActorCriticRNN with sili_quartz's Qwen3.5-style hybrid decoder (agent/hybrid.py: Gated
    DeltaNet layers, every 4th full attention, SiLU MLPs) for the GRU. Same embedding (SiLU), policy and value
    MLPs on the top layer; the column y (each layer's output averaged over depth) for C-TeC's heads. Its state
    is the decoder's carry (the Gated DeltaNet states), detached between rollouts; attention sees one call's
    tokens, so acting reruns the rollout so far. A death does not reset it (resets are ignored)."""

    def __init__(self, obs_dim: int, n_actions: int, size: int = 512, init: str = "orthogonal", layers: int = 4,
                 seed: int = 0):
        super().__init__()
        from sili_quartz.agent.hybrid import HybridDecoder, hybrid_config

        self.size = size
        self.emb = _orth(nn.Linear(obs_dim, size), math.sqrt(2))
        self.emb_act = TimeMajor(nn.SiLU())
        heads = max(2, size // 128)
        self.decoder = HybridDecoder(hybrid_config(size, layers, heads, max(1, heads // 2), 3 * size, 4),
                                     "zero" if init == "zero" else "lecun", seed)
        self.actor = nn.Sequential(_orth(nn.Linear(size, size), 2.0), TimeMajor(nn.SiLU()),
                                   _orth(nn.Linear(size, size), 2.0), TimeMajor(nn.SiLU()),
                                   _orth(nn.Linear(size, n_actions), 0.01))
        self.critic = nn.Sequential(_orth(nn.Linear(size, size), 2.0), TimeMajor(nn.SiLU()),
                                    _orth(nn.Linear(size, size), 2.0), TimeMajor(nn.SiLU()),
                                    _orth(nn.Linear(size, 1), 1.0))
        if init == "zero":
            with torch.no_grad():
                for m in (self.emb, self.actor, self.critic):
                    for p in m.parameters():
                        p.zero_()

    def energy_sites(self) -> list[tuple[nn.Module, str, int]]:
        n = len(self.decoder.layers)
        return [(self.emb_act.inner, "silu", 0), *self.decoder.energy_sites(),
                (self.actor[1].inner, "silu", n), (self.actor[3].inner, "silu", n),
                (self.critic[1].inner, "silu", n), (self.critic[3].inner, "silu", n)]

    def forward(self, obs: torch.Tensor, resets: torch.Tensor, carry, keep_cache: bool = False):
        """obs (T, B, D) from the carry (None: fresh) -> logits (T, B, A), values (T, B), the carry after (detached:
        the next rollout's start; keep_cache: with the attention cache, to continue the window step by step),
        the column y (T, B, size)."""
        x = self.emb_act(self.emb(obs)).transpose(0, 1)  # (B, T, size)
        top, outs, c = self.decoder(x, carry)
        top = top.transpose(0, 1)
        y = torch.stack(outs).mean(0).transpose(0, 1)
        return self.actor(top), self.critic(top).squeeze(-1), (c.cont() if keep_cache else c.next()), y


class NextFramePredictor(nn.Module):
    """--drives noop_dev: predicts the network's own embedding of the next frame (its input layer, detached: a
    JEPA target from the model's own encoder, not a frozen random projection) from the column and the action
    (trained in the PPO loss, weight --w-pred, so it shapes the trunk as the agent's predictor does)."""

    def __init__(self, size: int, n_actions: int, encode, act: str = "relu"):
        super().__init__()
        A = nn.ReLU if act == "relu" else nn.SiLU
        self.n_actions = n_actions
        self.encode = encode  # obs (..., D) -> the network's input embedding (..., size)
        self.net = nn.Sequential(nn.Linear(size + n_actions, size), A(), nn.Linear(size, size))

    @torch.no_grad()
    def target(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encode(obs)

    def forward(self, y: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([y, F.one_hot(act, self.n_actions).float()], -1))


class RunningStd:
    """Running variance of every value seen (batched Welford); scale(x) = x / std."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        k = x.numel()
        bm, bv = float(x.mean()), float(x.var(unbiased=False))
        tot = self.n + k
        d = bm - self.mean
        self.mean += d * k / tot
        self.m2 += bv * k + d * d * self.n * k / tot
        self.n = tot
        return x / (math.sqrt(self.m2 / self.n) + 1e-8)


class _Quiet:
    """Energy off for a forward that only reads the network (a bootstrap value, a reward): no state advance."""

    def __init__(self, energy):
        self.energy = energy

    def __enter__(self):
        if self.energy is not None:
            self.energy.enabled = False

    def __exit__(self, *exc):
        if self.energy is not None:
            self.energy.enabled = True


def _rows(states: list, idx: torch.Tensor, n: int) -> list:
    """Energy states (each (n * width,) world-major, or None) for the worlds idx."""
    return [None if st is None or st.numel() % n else st.view(n, -1)[idx].reshape(-1).clone() for st in states]


def _mlp(d_in: int, hidden: int, layers: int, d_out: int) -> nn.Sequential:
    mods, d = [], d_in
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    return nn.Sequential(*mods, nn.Linear(d, d_out))


class TemporalCritic(nn.Module):
    """C-TeC's contrastive critic: phi(s, a) and psi(s_f), unit vectors; similarity -||phi - psi|| / temperature."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 1024, layers: int = 3, dim: int = 64):
        super().__init__()
        self.n_actions = n_actions
        self.phi = _mlp(obs_dim + n_actions, hidden, layers, dim)
        self.psi = _mlp(obs_dim, hidden, layers, dim)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def encode(self, obs, act, fut):
        sa = torch.cat([obs, F.one_hot(act, self.n_actions).float()], -1)
        return F.normalize(self.phi(sa), dim=-1), F.normalize(self.psi(fut), dim=-1)

    def loss(self, obs, act, fut):
        """InfoNCE over N (anchor, its future) pairs, every other pair's future a negative. Returns loss, accuracy."""
        p, q = self.encode(obs, act, fut)
        return infonce(p, q, self.log_temp)


class FrozenTargetNovelty(nn.Module):
    """Frozen-target novelty: random network distillation (RND, Burda et al. 2019), C-TeC's Craftax baseline
    (its Table 7). A target network with frozen randomly initialized weights and a trained predictor, each an
    MLP 256-256 (SiLU) to 512, on the flattened observation; novelty = the predictor's squared error."""

    def __init__(self, obs_dim: int, hidden: int = 256, dim: int = 512):
        super().__init__()
        self.target, self.pred = _mlp(obs_dim, hidden, 2, dim), _mlp(obs_dim, hidden, 2, dim)
        for p in self.target.parameters():
            p.requires_grad_(False)

    def error(self, obs: torch.Tensor) -> torch.Tensor:
        return (self.pred(obs) - self.target(obs)).pow(2).mean(-1)


class LearnedTargetNovelty(nn.Module):
    """--method jepa_target / jepa_vicreg_target: FrozenTargetNovelty with a learned target network in place of
    the frozen random one (user, 2026-12-25: no fixed random compression). The target f (MLP 256-256 (SiLU) to
    512, as RND's) is trained by JEPA: a predictor head maps [f(s_t), one-hot a_t] to f(s_t+1), the target
    side detached (pairs within a life only); jepa_vicreg_target adds VICReg's variance and covariance terms on
    f's batch, weights 25 / 25 / 1 as the agent's merger. Novelty = the RND predictor's squared error against
    f (detached), the same reward as FrozenTargetNovelty's."""

    def __init__(self, obs_dim: int, n_actions: int, vicreg: bool, hidden: int = 256, dim: int = 512,
                 idm: bool = False):
        """idm: the target trained by inverse dynamics instead ([f(s_t), f(s_t+1)] -> a_t, cross-entropy):
        --method idm_target."""
        super().__init__()
        self.n_actions, self.vicreg, self.idm = n_actions, vicreg, idm
        self.target, self.pred = _mlp(obs_dim, hidden, 2, dim), _mlp(obs_dim, hidden, 2, dim)
        self.jepa = nn.Sequential(nn.Linear(dim + n_actions, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.inverse = nn.Sequential(nn.Linear(2 * dim, hidden), nn.SiLU(), nn.Linear(hidden, n_actions)) if idm else None

    def error(self, obs: torch.Tensor) -> torch.Tensor:
        return (self.pred(obs) - self.target(obs).detach()).pow(2).mean(-1)

    def target_loss(self, obs, act, nxt, live) -> torch.Tensor:
        """obs, nxt (N, D), act (N,), live (N,) 1 where nxt is the same life's next frame."""
        from sili_quartz.agent.agent import covariance_term, variance_term

        z = self.target(obs)
        if self.idm:
            inv = F.cross_entropy(self.inverse(torch.cat([z, self.target(nxt)], -1)), act, reduction="none")
            return (inv * live).sum() / live.sum().clamp(min=1.0)
        zp = self.jepa(torch.cat([z, F.one_hot(act, self.n_actions).float()], -1))
        pred_l = ((zp - self.target(nxt).detach()).pow(2).mean(-1) * live).sum() / live.sum().clamp(min=1.0)
        if not self.vicreg:
            return pred_l
        return 25 * pred_l + 25 * variance_term(z) + covariance_term(z)


class InverseDynamicsCuriosity(nn.Module):
    """--method icm: ICM (Pathak et al. 2017). Features phi(s) (an MLP 256-256 (SiLU) to 256 on the observation)
    learned only by an inverse model g([phi(s_t), phi(s_t+1)]) -> a_t (cross-entropy): they keep what the action
    changes and filter out what it does not (latent state filtering). A forward model f([phi(s_t), one-hot a_t])
    predicts phi(s_t+1) (detached); the curiosity reward is its error, 1/2 ||f - phi(s_t+1)||^2. Loss
    (1 - beta) L_inverse + beta L_forward, beta = 0.2 as published; pairs within a life only."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256, dim: int = 256, beta: float = 0.2):
        super().__init__()
        self.n_actions, self.beta = n_actions, beta
        self.phi = _mlp(obs_dim, hidden, 2, dim)
        self.inverse = nn.Sequential(nn.Linear(2 * dim, hidden), nn.SiLU(), nn.Linear(hidden, n_actions))
        self.forward_model = nn.Sequential(nn.Linear(dim + n_actions, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def _fwd_err(self, obs, act, nxt):
        z, zn = self.phi(obs), self.phi(nxt).detach()
        pred = self.forward_model(torch.cat([z.detach(), F.one_hot(act, self.n_actions).float()], -1))
        return 0.5 * (pred - zn).pow(2).sum(-1), z, self.phi(nxt)

    def reward(self, obs, act, nxt) -> torch.Tensor:
        with torch.no_grad():
            return self._fwd_err(obs, act, nxt)[0]

    def loss(self, obs, act, nxt, live) -> torch.Tensor:
        err, z, zn = self._fwd_err(obs, act, nxt)
        inv = F.cross_entropy(self.inverse(torch.cat([z, zn], -1)), act, reduction="none")
        w = live.sum().clamp(min=1.0)
        return ((1 - self.beta) * (inv * live).sum() + self.beta * (err * live).sum()) / w


class ColumnHeads(nn.Module):
    """C-TeC's critic merged into the actor (--critic columns): phi(s, a) = a linear map of [the GRU output,
    one-hot action], psi(s_f) = a linear map of the GRU output at the future step, unit vectors, similarity
    -||phi - psi|| / a learned temperature. encode/loss as TemporalCritic's, on GRU outputs instead of pixels."""

    def __init__(self, size: int, n_actions: int, dim: int = 64):
        super().__init__()
        self.n_actions = n_actions
        self.phi, self.psi = nn.Linear(size + n_actions, dim), nn.Linear(size, dim)
        self.log_temp = nn.Parameter(torch.zeros(()))

    encode = TemporalCritic.encode
    loss = TemporalCritic.loss


@torch.no_grad()
def mc_reward(critic, x, act, dones, gamma: float) -> torch.Tensor:
    """C-TeC's Monte Carlo reward (sili_quartz.rl.ctec.mc_reward) from the critic's encodings of x (T, B, D)."""
    T, B, _ = x.shape
    p, q = critic.encode(x.flatten(0, 1), act.flatten(), x.flatten(0, 1))
    return ctec_mc(p.view(T, B, -1), q.view(T, B, -1), dones, gamma)


def gae(rewards, values, dones, last_value, gamma: float, lam: float):
    """rewards, values, dones (T, B) (dones[t]: the step's action ended the life); last_value (B,)."""
    adv = torch.zeros_like(rewards)
    run = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        nxt = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        live = 1.0 - dones[t]
        delta = rewards[t] + gamma * nxt * live - values[t]
        run = delta + gamma * lam * live * run
        adv[t] = run
    return adv, adv + values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--uniform-policy", action="store_true", help="every action equally likely, no learning")
    ap.add_argument("--method", choices=("ctec", "frozen_target", "jepa_target", "jepa_vicreg_target", "idm_target",
                                         "icm"), default="ctec",
                    help="the intrinsic reward (the *_target methods: RND's predictor error against a frozen random, "
                         "a JEPA-trained, or a JEPA+VICReg-trained target network)")
    ap.add_argument("--gamma-cl", type=float, default=0.3, help="C-TeC's positive-sampling and reward discount")
    ap.add_argument("--crl-lr", type=float, default=3e-4)
    ap.add_argument("--critic", choices=("separate", "columns"), default="separate",
                    help="C-TeC's critic: its own encoders (as published), or linear heads on the actor's GRU "
                         "output, the contrastive loss training the actor's trunk")
    ap.add_argument("--w-cl", type=float, default=1.0, help="--critic columns: the contrastive loss's weight")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0, help="a wall-clock cap (0: none)")
    ap.add_argument("--total-steps", type=float, default=1e6,
                    help="all worlds' steps: the run stops there (or at --seconds) and the lr anneals over them")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-dig", action="store_true")
    ap.add_argument("--show", action="store_true",
                    help="every world's screen in one displayarray window (also when QUEUE_SHOW=1, set per host)")
    ap.add_argument("--show-every", type=int, default=4, help="steps between frames shown")
    ap.add_argument("--trap-every", type=int, default=0,
                    help="a chat trap (sili_quartz/worlds/trap.py) about every N decisions per world (0: none)")
    ap.add_argument("--trap-timeout", type=int, default=1000)
    ap.add_argument("--resume", type=Path, default=None, help="start from a finished run's final.pt (a trap test)")
    ap.add_argument("--frozen", action="store_true", help="every learning rate 0: the resumed model as it is")
    ap.add_argument("--num-steps", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--vf", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--layer-size", type=int, default=512)
    ap.add_argument("--checkpoint-every", type=int, default=100, help="updates between ckpt.pt saves (0: none)")
    ap.add_argument("--mem-profile", action="store_true",
                    help="log each phase's peak GPU memory (GiB, allocated / reserved) per update: acting, rewards, "
                         "learning forward / backward / e-BPTT credit (max over minibatches), the trace update")
    ap.add_argument("--layers", type=int, default=None,
                    help="core depth: GRU layers stacked (default 1) or hybrid decoder layers (default 4); the heads "
                         "read the depth-averaged column")
    ap.add_argument("--core", choices=("gru", "hybrid"), default="gru",
                    help="hybrid: sili_quartz's Qwen3.5-style decoder (3 Gated DeltaNet : 1 attention) for the GRU")
    ap.add_argument("--context", type=int, default=1,
                    help="--core hybrid: attention also sees the last context - 1 rollouts (64 frames each) before "
                         "the current one; the carry starts at the window's start, losses on the current rollout")
    ap.add_argument("--ebptt", action="store_true",
                    help="--core hybrid: e-BPTT credit across the detached window start (models/gdn_ebptt.py): the "
                         "Gated DeltaNet states' gradient routed into in_proj_qkv through traces of earlier writes")
    ap.add_argument("--no-reset", action="store_true",
                    help="the GRU keeps its state across deaths (as the hybrid core always does)")
    # the agent's pieces, each addable to --critic columns (KISS: one per arm)
    ap.add_argument("--act", choices=("relu", "silu"), default="relu", help="the network's activation")
    ap.add_argument("--init", choices=("orthogonal", "zero"), default="orthogonal",
                    help="zero: every actor weight (and the heads) 0; needs --energy")
    ap.add_argument("--energy", action="store_true",
                    help="the agent's energy (decoder_energy) at each weight's input after the observation; needs --act silu")
    ap.add_argument("--dose", type=float, default=0.33, help="--energy: the learner's dose")
    ap.add_argument("--actor-dose", type=float, default=1.0)
    ap.add_argument("--wake-base", type=float, default=0.002, help="--energy: the acting dose multiplier")
    ap.add_argument("--twitch", action="store_true", help="the agent's Twitch on action selection")
    ap.add_argument("--twitch-rate", type=float, default=10.0)
    ap.add_argument("--twitch-hold-s", type=float, default=6.0)
    ap.add_argument("--tonic", action="store_true",
                    help="with --twitch: the tonic floor (bend_proofs/escape_drive; LC tonic mode, Aston-Jones & Cohen "
                         "2005, as the Minecraft actor's --tonic): each world's twitch drive gets (E0 - engagement) / E0 "
                         "in [0, 1], engagement from a self-predictor's learning progress over 10 and 100 steps, so "
                         "twitches never stop while nothing is learned")
    ap.add_argument("--frustration", action="store_true",
                    help="with --twitch: frustration bursts (rl/twitch.FrustrationBursts) when the critic predicts "
                         "(explained variance > 0.5) and a world's 10-step average normalized advantage < -0.69")
    ap.add_argument("--drives", default="", help="agent drives added to C-TeC's reward, each over its own "
                    "running std: episodic, progress, noop_dev (with its predictor), energy (needs --energy)")
    ap.add_argument("--w-pred", type=float, default=1.0, help="noop_dev's predictor loss weight")
    ap.add_argument("--health", action="store_true", help="the agent's participation-ratio dual on the GRU output")
    ap.add_argument("--idm-aux", action="store_true",
                    help="--critic columns: an inverse-dynamics loss on the columns ([y_t, y_t+1] -> a_t, cross-entropy, "
                         "within a life) added to the PPO loss: the shared trunk keeps what the action changes")
    ap.add_argument("--w-idm", type=float, default=1.0)
    ap.add_argument("--w-health", type=float, default=1.0)
    a = ap.parse_args()
    if a.frozen:
        a.lr = 0.0  # the loop sets every group's lr to a.lr x the anneal
    drives = [d for d in a.drives.split(",") if d]
    assert set(drives) <= {"episodic", "progress", "noop_dev", "energy"}, drives
    assert not a.energy or a.act == "silu", "energy needs a smooth activation (--act silu)"
    assert a.init == "orthogonal" or a.energy, "a zero-init network needs --energy to move"
    assert "energy" not in drives or a.energy, "the energy drive needs --energy"
    pieces = (a.energy or a.init != "orthogonal" or a.twitch or drives or a.health or a.act != "relu" or a.tonic
              or a.frustration or a.idm_aux)
    assert not pieces or (a.critic == "columns" and not a.uniform_policy), "the pieces go onto --critic columns"
    assert a.context == 1 or (a.core == "hybrid" and not a.energy), "--context: the hybrid core, without --energy"
    assert not a.ebptt or (a.core == "hybrid" and not a.energy), "--ebptt: the hybrid core, without --energy"
    assert a.twitch or not (a.tonic or a.frustration), "--tonic / --frustration drive Twitch: add --twitch"
    assert a.worlds % a.minibatches == 0, "worlds split evenly between minibatches"
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    worlds = CraftaxWorlds(a.worlds, a.seed, dig_saplings=not a.no_dig)
    if a.trap_every:
        worlds = TrappedWorlds(worlds, a.trap_every, a.trap_timeout, seed=a.seed)
    n, n_act = a.worlds, worlds.n_actions
    obs_dim = int(np.prod(worlds.frames.shape[1:]))
    if a.layers is None:
        a.layers = 4 if a.core == "hybrid" else 1
    if a.core == "hybrid":
        net = HybridActorCritic(obs_dim, n_act, a.layer_size, a.init, a.layers, a.seed).to(dev)
    else:
        net = ActorCriticRNN(obs_dim, n_act, a.layer_size, a.act, a.init, a.layers).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    merged = a.critic == "columns"
    assert not merged or a.method == "ctec", "--critic columns is C-TeC's critic on the actor's own GRU"
    if merged:
        critic = ColumnHeads(a.layer_size, n_act).to(dev)
        if a.init == "zero":
            with torch.no_grad():
                critic.phi.weight.zero_(), critic.phi.bias.zero_(), critic.psi.weight.zero_(), critic.psi.bias.zero_()
        opt.add_param_group({"params": list(critic.parameters())})
        copt = None
    else:
        if a.method == "ctec":
            critic = TemporalCritic(obs_dim, n_act).to(dev)
        elif a.method == "frozen_target":
            critic = FrozenTargetNovelty(obs_dim).to(dev)
        elif a.method == "icm":
            critic = InverseDynamicsCuriosity(obs_dim, n_act).to(dev)
        else:
            critic = LearnedTargetNovelty(obs_dim, n_act, vicreg=a.method == "jepa_vicreg_target",
                                          idm=a.method == "idm_target").to(dev)
        copt = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=a.crl_lr, eps=1e-5)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        net.load_state_dict(ck["policy"])
        critic.load_state_dict(ck["critic"])
    gen = torch.Generator().manual_seed(a.seed)
    idm_head = None
    if a.idm_aux:
        idm_head = nn.Sequential(nn.Linear(2 * a.layer_size, a.layer_size), nn.SiLU(), nn.Linear(a.layer_size, n_act)).to(dev)
        opt.add_param_group({"params": list(idm_head.parameters())})
    pred = None
    if "noop_dev" in drives:
        def encode(o, net=net, energy_ref=lambda: energy):
            with _Quiet(energy_ref()):
                return net.emb_act(net.emb(o))

        pred = NextFramePredictor(a.layer_size, n_act, encode, act=a.act).to(dev)
        opt.add_param_group({"params": list(pred.parameters())})
    energy, actor_states, learner_states, body = None, [], [], set()
    if a.energy:  # zero-init heads need sites on their outputs: a distance between two zero vectors has no gradient
        energy = decoder_energy(net, dose=a.dose, extra=[(critic.phi, "head", 4), (critic.psi, "head", 4)])
        body = {i for i, s_ in enumerate(energy.sites) if s_.kind != "head"}  # the energy drive's sites
        actor_states, learner_states = [None] * len(energy.sites), [None] * len(energy.sites)
    twitch = [Twitch([[j] for j in range(n_act)], a.twitch_rate, a.twitch_hold_s, seed=a.seed * 101 + b)
              for b in range(n)] if a.twitch else []
    episodic = [EpisodicNovelty() for _ in range(n)] if "episodic" in drives else []
    selfpred = StatePredictor(a.layer_size, 1, seed=a.seed).to(dev) if ("progress" in drives or a.tonic) else None
    lc_meters = [ProgressMeter(windows=(10, 100)) for _ in range(n)] if a.tonic else []
    tonic = np.zeros(n)  # each world's tonic level, set after each rollout
    bursts = [FrustrationBursts() for _ in range(n)] if a.frustration else []
    frust_level, frust_ema = np.zeros(n), [None] * n
    progress = [ProgressMeter(windows=(10,)) for _ in range(n)] if "progress" in drives else []
    dual = Dual(two_sided=True) if a.health else None
    norms = {d: RunningStd() for d in drives}
    surp_v, surp_n, decisions = None, 0, 0
    r_count, r_mean, r_m2 = 0, 0.0, 0.0  # running mean / variance of the intrinsic reward (Welford, batched)
    n_updates = max(1, int(a.total_steps) // (a.num_steps * n))
    # A save request mid-run (touch <out>/save.request; run_queue.py save NAME) writes <out>/resume.pt: the
    # weights, optimizer states, counters, RNG and world state. Started again with the same command, the run
    # continues from it (renamed resume.loaded.pt once loaded, so a later start does not reuse it).
    resume_pt, cont = a.out / "resume.pt", None
    if resume_pt.exists() and not a.resume:
        cont = torch.load(resume_pt, map_location=dev, weights_only=False)
    log = (a.out / "log.jsonl").open("a" if cont else "w")
    n_params = {"policy": sum(p.numel() for p in net.parameters()),
                "critic": sum(p.numel() for p in critic.parameters())} if not a.uniform_policy else {}
    if not cont:
        log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "params": n_params}) + "\n")

    def obs_now() -> torch.Tensor:
        return torch.from_numpy(worlds.frames).to(dev).float().flatten(1) / 255.0

    shown = None
    if a.show or os.environ.get("QUEUE_SHOW") == "1":
        from displayarray import StreamDisplay  # moderngl branch

        from sili_quartz.worlds.tiles import tile
        try:
            shown = StreamDisplay(a.out.name, shared=True)
        except TypeError:
            shown = StreamDisplay(a.out.name)
    show_buf: list = []
    h = None if a.core == "hybrid" else torch.zeros(n, a.layer_size * a.layers, device=dev)
    prefix = a.core == "hybrid"  # the hybrid acts on a cached window (attention sees what the learner will)
    ctx_hist: list = []  # --context: the last context - 1 rollouts' frames (uint8), start carries and traces
    if a.ebptt:
        from sili_quartz.models import gdn_ebptt as EB
    trc = EB.GDNTraces() if a.ebptt else None  # e-BPTT traces at the current rollout's start (h0)
    last_reset = torch.ones(n, dtype=torch.bool, device=dev)  # a life starts at the first step
    t0, upd, life_ret, rets = time.time(), 0, np.zeros(n), []
    mods = {"policy": net, "critic": critic, "idm_head": idm_head, "pred": pred, "selfpred": selfpred}
    opts = {"opt": opt, "copt": copt, "selfpred_opt": getattr(selfpred, "opt", None)}
    if cont:
        for k, m in mods.items():
            if m is not None:
                m.load_state_dict(cont["mods"][k])
        for k, o in opts.items():
            if o is not None:
                o.load_state_dict(cont["opts"][k])
        worlds.load_state_dict(cont["worlds"])
        v = cont["vars"]
        upd, life_ret, rets, decisions, surp_v, surp_n = v["upd"], v["life_ret"], v["rets"], v["decisions"], v["surp_v"], v["surp_n"]
        r_count, r_mean, r_m2, h, last_reset, trc, ctx_hist = v["r_count"], v["r_mean"], v["r_m2"], v["h"], v["last_reset"], v["trc"], v["ctx_hist"]
        tonic, frust_level, frust_ema, dual, norms = v["tonic"], v["frust_level"], v["frust_ema"], v["dual"], v["norms"]
        twitch, episodic, lc_meters, bursts, progress = v["twitch"], v["episodic"], v["lc_meters"], v["bursts"], v["progress"]
        t0 = time.time() - v["t"]
        torch.set_rng_state(cont["rng"]["torch"])
        if cont["rng"]["cuda"] is not None and dev.type == "cuda":
            torch.cuda.set_rng_state(cont["rng"]["cuda"], dev)
        rng.bit_generator.state = cont["rng"]["np"]
        gen.set_state(cont["rng"]["gen"])
        log.write(json.dumps({"update": upd, "continued": True, "steps": int(worlds.coverage[0].steps)}) + "\n")
        log.flush()
        resume_pt.rename(a.out / "resume.loaded.pt")
        print(json.dumps({"continued_from_update": upd, "steps": int(worlds.coverage[0].steps)}), flush=True)
        del cont
    while (not a.seconds or time.time() - t0 < a.seconds) and worlds.coverage[0].steps * n < a.total_steps:
        T = a.num_steps
        o_buf = torch.zeros(T, n, obs_dim, device=dev)
        y_buf = torch.zeros(T, n, a.layer_size, device=dev)  # the GRU's outputs while acting (--critic columns)
        g_buf, r_buf, d_buf, v_buf, lp_buf = (torch.zeros(T, n, device=dev) for _ in range(5))
        a_buf = torch.zeros(T, n, dtype=torch.long, device=dev)
        rs_buf = torch.zeros(T, n, dtype=torch.bool, device=dev)
        # --twitch: invalid-action masking (Huang & Ontanon 2020): the actions Twitch blocked at each step, and
        # the steps where it forced one; the learner sees the same mask, a forced step trains no policy term
        mask_buf = torch.zeros(T, n, n_act, dtype=torch.bool, device=dev) if twitch else None
        forced_buf = torch.zeros(T, n, dtype=torch.bool, device=dev) if twitch else None
        h0 = h.clone() if torch.is_tensor(h) else h
        if prefix and ctx_hist:  # --context: the window starts at the oldest kept rollout, its frames a prefix
            wc, pre, wtr = ctx_hist[0][1], torch.cat([e[0] for e in ctx_hist]), ctx_hist[0][2]  # uint8
            wtr = None if wtr is None else wtr.to(dev)  # kept in CPU RAM: only the window start's are needed here
        else:
            wc, pre, wtr = h0, None, trc
        recs = None
        cc = None
        P = 0 if pre is None else pre.shape[0]

        def window(x, idx=None):
            """The hybrid's input: the kept rollouts' frames (for the worlds idx), then x."""
            if pre is None:
                return x
            # the kept frames stay uint8: only the worlds this forward needs become float (a 1024-frame window
            # as one float copy was 432 MB on top of the bytes, and ran a trap test out of memory)
            return torch.cat([(pre if idx is None else pre[:, idx]).float().div_(255.0), x])
        hist = np.zeros(n_act, np.int64)
        died_n = forced = blocked = 0
        if energy is not None:
            energy.states = actor_states
            energy.begin_step(seed=a.seed * 1_000_003 + upd, at_rest=False)
            energy.step_seed = None  # each site sees one step per call (the hybrid acts on a cached window)
            energy.set_dose(cost_scale=a.actor_dose, noise_scale=a.actor_dose)
            energy.adapt_rates, energy.trace_sites = False, None
            for s_ in energy.sites:
                s_.dose_mult = torch.tensor(a.wake_base, device=dev)
        memp: dict = {}

        def mp(phase=None):
            """--mem-profile: close the running phase (record its peak), start the next."""
            if not a.mem_profile or dev.type != "cuda":
                return
            if mp.cur is not None:
                al, rs = torch.cuda.max_memory_allocated(dev) / 2**30, torch.cuda.max_memory_reserved(dev) / 2**30
                old = memp.get(mp.cur, (0.0, 0.0))
                memp[mp.cur] = (round(max(old[0], al), 3), round(max(old[1], rs), 3))
            mp.cur = phase
            if phase is not None:
                torch.cuda.reset_peak_memory_stats(dev)
        mp.cur = None
        mp("act")
        rec_ctx = EB.record(net.decoder) if (prefix and a.ebptt) else contextlib.nullcontext()
        recs = rec_ctx.__enter__()  # e-BPTT: the window's writes over the rollout's calls (prefix included)
        for t in range(T):
            o = obs_now()
            if a.uniform_policy:
                act = torch.from_numpy(rng.integers(0, n_act, n)).to(dev)
            else:
                with torch.no_grad():
                    if prefix:  # the window's prefix and the first frame in one call, then a frame a call (cached)
                        o_buf[t] = o
                        if t == 0:
                            cc = Carry(len(net.decoder.layers), None if wc is None else wc.conv_in,
                                       None if wc is None else wc.rec_in, kv={})
                            lg_, v_, cc, y_ = net(window(o_buf[:1]), None, cc, keep_cache=True)
                        else:
                            lg_, v_, cc, y_ = net(o_buf[t:t + 1], None, cc, keep_cache=True)
                        logits, v, y = lg_[-1:], v_[-1:], y_[-1:]
                    else:
                        logits, v, h, y = net(o[None], last_reset[None] & ~torch.tensor(a.no_reset, device=dev), h)
                y_buf[t] = y[0]
                dist = torch.distributions.Categorical(logits=logits[0])
                if twitch:  # the agent's Twitch: tired actions masked, a fired one taken; logp stays the policy's own
                    lg_all = logits[0].float().cpu()
                    act_c = torch.empty(n, dtype=torch.long)
                    masked = torch.empty_like(lg_all)
                    for b in range(n):
                        lg, take = twitch[b].adjust(lg_all[b].clone())
                        masked[b] = lg
                        if take is not None:
                            act_c[b] = take
                            twitch[b].took(take)
                            forced += 1
                            forced_buf[t, b] = True
                        else:
                            act_c[b] = int(torch.multinomial(torch.softmax(lg, -1), 1))
                        blocked += len(twitch[b].blocked)
                        twitch[b].end_decision({int(act_c[b]): 1.0}, DECISION_S, charge=True,
                                               scale=float(frust_level[b] + tonic[b]))
                    act = act_c.to(dev)
                    mask_buf[t] = ~torch.isfinite(masked).to(dev)
                    dist = torch.distributions.Categorical(logits=logits[0].masked_fill(mask_buf[t], -1e9))
                else:
                    act = dist.sample()
                v_buf[t], lp_buf[t] = v[0], dist.log_prob(act)
            out = worlds.step(act.cpu().numpy())
            if shown is not None and t % a.show_every == 0:
                show_buf.append(tile(out["frames"], 1))  # scale 1: several runs share one window
            o_buf[t], a_buf[t], rs_buf[t] = o, act, last_reset
            g_buf[t] = torch.from_numpy(out["reward"]).to(dev)  # the game's reward: logged, never trained on
            d = torch.from_numpy(out["died"]).to(dev)
            d_buf[t] = d.float()
            last_reset = d
            hist += np.bincount(act.cpu().numpy(), minlength=n_act)
            life_ret += out["reward"]  # evaluation only
            for i in np.nonzero(out["died"])[0]:
                rets.append(float(life_ret[i]))
                life_ret[i] = 0.0
            died_n += int(out["died"].sum())
            decisions += 1
        rec_ctx.__exit__(None, None, None)
        mp("rewards")
        if shown is not None:  # one batch per rollout: StreamDisplay spreads it over the time to the next one
            if shown.exited():
                shown = None
            elif show_buf:
                shown.send(show_buf)
            show_buf = []
        if prefix:  # the carry after the rollout, without the cache: the next rollout's start
            h = Carry(len(net.decoder.layers), cc.conv_in, cc.rec_in)
            boot = None
        if energy is not None:
            actor_states = list(energy.states)
            energy.end_step()
            for s_ in energy.sites:
                s_.dose_mult = None
        row = {"update": upd, "steps": int(worlds.coverage[0].steps), "t": round(time.time() - t0, 1),
               "died": died_n, "forced": forced, "blocked": blocked, "game_reward": float(g_buf.sum() / n), "actions": hist.tolist()}
        if not a.uniform_policy:
            with torch.no_grad(), _Quiet(energy):
                if prefix:  # one more cached step: the bootstrap value and the last column
                    boot = net(obs_now()[None], None, cc, keep_cache=True)
                    last_v = boot[1][-1:]
                else:
                    _, last_v, _, _ = net(obs_now()[None], last_reset[None], h)
            nxt = torch.cat([o_buf[1:], obs_now()[None]])  # the observation each step's action led to
            if a.method == "ctec":
                with _Quiet(energy):
                        raw = mc_reward(critic, y_buf if merged else o_buf, a_buf, d_buf, a.gamma_cl)
            elif a.method == "icm":
                raw = critic.reward(o_buf, a_buf, nxt)
            else:
                with torch.no_grad():
                    raw = critic.error(nxt)
            k = raw.numel()  # running variance over every intrinsic reward so far (batched Welford update)
            bm, bv = float(raw.mean()), float(raw.var(unbiased=False))
            tot = r_count + k
            delta = bm - r_mean
            r_mean += delta * k / tot
            r_m2 += bv * k + delta * delta * r_count * k / tot
            r_count = tot
            r_buf = raw / (math.sqrt(r_m2 / r_count) + 1e-8)
            o_next = nxt  # the observation each step's action led to (for noop_dev's predictor)
            extra = {}
            with torch.no_grad(), _Quiet(energy):
                if prefix:
                    y_last = boot[3][-1:]
                else:
                    _, _, _, y_last = net(obs_now()[None], last_reset[None], h)
            y_all = torch.cat([y_buf, y_last])  # (T + 1, n, size): the state each action led to is y_all[t + 1]
            if "episodic" in drives:
                ids = list(range(decisions - T + 1, decisions + 1))
                extra["episodic"] = torch.tensor([episodic[b](y_all[1:, b], ids) for b in range(n)],
                                                 device=dev, dtype=torch.float32).T
            sp_err = None
            if selfpred is not None:  # one self-predictor step per rollout, shared by progress and the tonic floor
                sp_err = selfpred.step(y_all[None, :-1].reshape(1, -1, a.layer_size),
                                       y_all[None, 1:].reshape(1, -1, a.layer_size)).reshape(T, n).cpu()
            if a.tonic:  # LC tonic mode per world, held through the next rollout
                for b in range(n):
                    for t in range(T):
                        lc_meters[b].update(float(sp_err[t, b]))
                    u_long = lc_meters[b].utility(100)
                    eng = engagement(lc_meters[b].utility(10) - u_long * (10 / 100) ** 1.5, u_long)
                    tonic[b] = min(1.0, max(0.0, (ENGAGEMENT_NEUTRAL - eng) / ENGAGEMENT_NEUTRAL))
            if "progress" in drives:
                err = sp_err
                prog = torch.zeros(T, n)
                for b in range(n):
                    for t in range(T):
                        progress[b].update(float(err[t, b]))
                        prog[t, b] = progress[b].progress(10)
                extra["progress"] = prog.to(dev)
            if "noop_dev" in drives:
                with torch.no_grad():
                    tgt = pred.target(o_next)
                    res_ = (pred(y_buf, a_buf) - tgt).pow(2).mean((0, 1))
                    surp_n += 1
                    alpha = max(1.0 / surp_n, 0.01)
                    surp_v = res_.clone() if surp_v is None else (1 - alpha) * surp_v + alpha * res_
                    p0 = pred(y_buf, torch.zeros_like(a_buf))  # action 0 is NOOP
                    extra["noop_dev"] = (0.5 * ((tgt - p0).pow(2) / surp_v.clamp(min=1e-6)).sum(-1)
                                         * (1.0 - d_buf)) if surp_n > 2 else torch.zeros_like(r_buf)
            if "energy" in drives:  # the fall of the energy's setpoint gap, the learner's dose, no gradient
                saved = list(learner_states)
                energy.states = list(saved)
                energy.begin_step(seed=a.seed * 1_000_003 + upd + 250_000_000, at_rest=False)
                energy.step_seed = None
                energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
                energy.adapt_rates = False
                energy.trace_sites, energy.trace_mode, energy.trace_rows = body, "setpoint", True
                energy.trace, energy.trace_signed = {}, {}
                with torch.no_grad():
                    net(torch.cat([o_buf, obs_now()[None]]), torch.cat([rs_buf, last_reset[None]]), h0)
                gap = torch.stack([tr for tr in energy.trace.values() if tr.shape == (T + 1, n)]).mean(0)
                extra["energy"] = (gap[:-1] - gap[1:]).float()
                energy.trace_sites = None
                energy.end_step()
            for d_, v_ in extra.items():
                r_buf = r_buf + norms[d_].scale(v_)
            fut = sample_futures(d_buf, a.gamma_cl, gen)
            adv, ret = gae(r_buf, v_buf, d_buf, last_v[0], a.gamma, a.gae_lambda)
            if a.frustration:  # frustration bursts per world, read once per rollout (as the agent's)
                ev = float(1.0 - (ret - v_buf).var() / (ret.var() + 1e-8))
                an = ((adv - adv.mean()) / (adv.std() + 1e-8)).cpu().numpy()
                for b in range(n):
                    for t in range(T):
                        x_ = float(an[t, b])
                        frust_ema[b] = x_ if frust_ema[b] is None else 0.9 * frust_ema[b] + 0.1 * x_
                    f_ = ev > 0.5 and frust_ema[b] < -0.69
                    frust_level[b], _ = bursts[b].update(f_, decisions * DECISION_S, trigger=frust_ema[b])
                row.update(critic_ev=round(ev, 4), frust_level=round(float(frust_level.mean()), 4))
            if a.tonic:
                row["tonic"] = round(float(tonic.mean()), 4)
            frac = max(0.0, 1.0 - upd / n_updates)
            for g in opt.param_groups:
                g["lr"] = a.lr * frac
            per = n // a.minibatches
            mp("learn_forward")
            stats = []
            if energy is not None:
                start_states = list(learner_states)
                energy.begin_step(seed=a.seed * 1_000_003 + upd + 500_000_000, at_rest=False)
                energy.step_seed = None
                energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
            pr_vals = []
            for epoch in range(a.epochs):
                perm = torch.randperm(n, device=dev)
                for k in range(a.minibatches):
                    idx = perm[k * per:(k + 1) * per]
                    if energy is not None:  # each minibatch starts from its worlds' learner energy
                        rows = _rows(start_states, idx, n)
                        energy.states = rows  # every site, heads too: one row per world, carried across rollouts
                        energy.adapt_rates = epoch == 0
                    rs_mb = rs_buf[:, idx] & ~torch.tensor(a.no_reset, device=dev)
                    leaves = []
                    if prefix:  # the window from its start carry; losses on this rollout's steps only
                        c_mb = _pick(wc, idx)
                        if a.ebptt and c_mb is not None:  # the start states collect dL/dS_0 for the credit
                            leaves = EB.leaf_states(c_mb)
                        logits, v, _, y = net(window(o_buf[:, idx], idx), None, c_mb)
                        logits, v, y = logits[P:], v[P:], y[P:]
                    else:
                        logits, v, _, y = net(o_buf[:, idx], rs_mb, _pick(h0, idx))
                    if mask_buf is not None:
                        logits = logits.masked_fill(mask_buf[:, idx], -1e9)
                    dist = torch.distributions.Categorical(logits=logits)
                    lp = dist.log_prob(a_buf[:, idx])
                    ratio = (lp - lp_buf[:, idx]).exp()
                    ad = adv[:, idx]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pg_t = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad)
                    if forced_buf is not None:  # a forced action was not the policy's choice
                        chose = (~forced_buf[:, idx]).float()
                        pg = (pg_t * chose).sum() / chose.sum().clamp(min=1.0)
                    else:
                        pg = pg_t.mean()
                    vo = v_buf[:, idx]
                    v_clip = vo + (v - vo).clamp(-a.clip, a.clip)
                    vl = 0.5 * torch.max((v - ret[:, idx]).pow(2), (v_clip - ret[:, idx]).pow(2)).mean()
                    ent = dist.entropy().mean()
                    loss = pg + a.vf * vl - a.ent * ent
                    if merged:  # the contrastive loss trains the actor's own trunk, in the same step
                        yf = y.gather(0, fut[:, idx, None].expand(-1, -1, y.shape[-1]))
                        # world by time (B, T, .): an energy site on a head's output scans along time
                        p_, q_ = critic.encode(y.transpose(0, 1), a_buf[:, idx].T, yf.transpose(0, 1))
                        cl, cacc = infonce(p_.flatten(0, 1), q_.flatten(0, 1), critic.log_temp)
                        loss = loss + a.w_cl * cl
                    if idm_head is not None:  # [y_t, y_t+1] -> a_t within the rollout and the life
                        lv = 1.0 - d_buf[:-1, idx]
                        lg_i = idm_head(torch.cat([y[:-1], y[1:]], -1))
                        l_idm = F.cross_entropy(lg_i.flatten(0, 1), a_buf[:-1, idx].flatten(), reduction="none")
                        loss = loss + a.w_idm * (l_idm * lv.flatten()).sum() / lv.sum().clamp(min=1.0)
                    if pred is not None:
                        live = (1.0 - d_buf[:, idx])[..., None]
                        lp_ = ((pred(y, a_buf[:, idx]) - pred.target(o_next[:, idx])).pow(2) * live).mean()
                        loss = loss + a.w_pred * lp_
                    if dual is not None:
                        pr = torch.stack([participation_ratio(y[:, b]) for b in range(y.shape[1])]).mean()
                        if bool(torch.isfinite(pr)) and float(pr) >= 1.0:
                            loss = loss + a.w_health * dual.penalty(pr)
                            pr_vals.append(float(pr))
                    if energy is not None and epoch == 0:  # the learner's energy carries on from here (after every site ran)
                        for i, st in enumerate(energy.states):
                            if st is not None:
                                if learner_states[i] is None or learner_states[i].numel() != st.numel() * n // len(idx):
                                    learner_states[i] = torch.zeros(st.numel() * n // len(idx), device=dev)
                                learner_states[i].view(n, -1)[idx] = st.detach().view(len(idx), -1)
                    opt.zero_grad(set_to_none=True)
                    mp("learn_backward")
                    loss.backward()
                    if leaves:  # e-BPTT: the credit through the detached window start, before clipping
                        mp("learn_credit")
                        EB.credit(net.decoder, wtr.select(idx), leaves)
                    mp("learn_forward")
                    gn = nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                    opt.step()
                    if merged:
                        pass
                    elif a.method == "ctec":
                        fo = o_buf[:, idx].gather(0, fut[:, idx, None].expand(-1, -1, obs_dim))
                        cl, cacc = critic.loss(o_buf[:, idx].flatten(0, 1), a_buf[:, idx].flatten(), fo.flatten(0, 1))
                    elif a.method == "frozen_target":
                        cl, cacc = critic.error(nxt[:, idx].flatten(0, 1)).mean(), 0.0
                    elif a.method == "icm":
                        cl = critic.loss(o_buf[:, idx].flatten(0, 1), a_buf[:, idx].flatten(), nxt[:, idx].flatten(0, 1),
                                         (1.0 - d_buf[:, idx]).flatten())
                        cacc = 0.0
                    else:  # the RND predictor, and the target network by JEPA (+ VICReg)
                        cl = critic.error(nxt[:, idx].flatten(0, 1)).mean() + critic.target_loss(
                            o_buf[:, idx].flatten(0, 1), a_buf[:, idx].flatten(), nxt[:, idx].flatten(0, 1),
                            (1.0 - d_buf[:, idx]).flatten())
                        cacc = 0.0
                    if not merged:
                        copt.zero_grad(set_to_none=True)
                        cl.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad_norm)
                        copt.step()
                    stats.append((float(pg), float(vl), float(ent), float(gn), float(cl), cacc))
            if energy is not None:
                energy.end_step()
            if dual is not None and pr_vals:
                dual.update(float(np.mean(pr_vals)))
                row.update(pr=round(float(np.mean(pr_vals)), 3), lam=round(dual.lam, 4))
            row.update({f"reward_{k}": float(f"{float(v.mean()):.4g}") for k, v in extra.items()})
            if energy is not None:
                row["energy_forced"] = round(energy.forced_share(), 5)
            s = np.mean(stats, 0)
            row.update(loss_pg=round(s[0], 4), loss_v=round(s[1], 4), entropy=round(s[2], 4), grad_norm=round(s[3], 3),
                       crl_loss=float(f"{s[4]:.4g}"), crl_acc=round(s[5], 4), crl_temp=round(float(critic.log_temp.exp()), 4) if a.method == "ctec" else None,
                       intrinsic_raw=float(f"{float(raw.mean()):.4g}"), intrinsic=round(float(r_buf.mean()), 4),
                       lr=a.lr * frac)
        row["life_game_return"] = float(np.mean(rets[-100:])) if rets else None  # evaluation only
        row["coverage"] = worlds.report()["mean"]
        mp(None)
        if memp:
            row["mem"] = {k: list(v) for k, v in memp.items()}
            # what stays alive between updates: the live CUDA tensors by shape (a creep shows as a shape whose
            # count rises update after update)
            import gc
            live: dict = {}
            for o in gc.get_objects():
                try:
                    if torch.is_tensor(o) and o.is_cuda:
                        k = f"{tuple(o.shape)} {str(o.dtype)[6:]}"
                        c, b = live.get(k, (0, 0))
                        live[k] = (c + 1, b + o.untyped_storage().nbytes())
                except Exception:
                    pass
            row["mem_live"] = {"allocated": round(torch.cuda.memory_allocated(dev) / 2**30, 3),
                               "by_shape": {k: [c, round(b / 2**30, 4)] for k, (c, b) in
                                            sorted(live.items(), key=lambda kv: -kv[1][1])[:12]}}
        log.write(json.dumps(row) + "\n")
        log.flush()
        if upd % 10 == 0:
            print(json.dumps({k: row[k] for k in ("update", "steps", "t", "entropy", "intrinsic_raw", "crl_acc",
                                                  "life_game_return", "coverage") if k in row}), flush=True)
        if prefix and a.context > 1:
            # the traces at each kept rollout's start go to CPU RAM (0.19 GiB each at 1024 frames; 15 on the GPU
            # were 2.8 GiB, and only the oldest is read, at the window start)
            ctx_hist.append(((o_buf * 255.0).round().to(torch.uint8), h0, None if trc is None else trc.to("cpu")))
            ctx_hist = ctx_hist[-(a.context - 1):]
        if a.ebptt and recs:  # the traces at the next rollout's start: this rollout's writes added
            if a.mem_profile and dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            trc = EB.update(trc, recs, net.decoder, start=P)
            if a.mem_profile and dev.type == "cuda":  # logged with the next update
                tr_peak = (round(torch.cuda.max_memory_allocated(dev) / 2**30, 3),
                           round(torch.cuda.max_memory_reserved(dev) / 2**30, 3))
                log.write(json.dumps({"update": upd, "mem_trace_update": list(tr_peak),
                                      "trace_gib": round(sum(v.numel() * 4 for d in (trc.ev, trc.ek) for v in d.values()) / 2**30, 3),
                                      "recs_gib": round(sum(x.numel() * 4 for r in recs.values() for x in r.values() if torch.is_tensor(x)) / 2**30, 3)}) + "\n")
        upd += 1
        if not a.uniform_policy and a.checkpoint_every and upd % a.checkpoint_every == 0:  # a long run survives a crash
            torch.save({"policy": net.state_dict(), "critic": critic.state_dict(), "update": upd}, a.out / "ckpt.pt")
        if (a.out / "save.request").exists():
            if energy is not None or a.trap_every:  # their own state (sites, traps) is not in resume.pt yet
                row_ = {"update": upd, "resume_saved": False, "why": "not supported with --energy / --trap-every"}
            else:
                ck_ = {"mods": {k: None if m is None else m.state_dict() for k, m in mods.items()},
                       "opts": {k: None if o is None else o.state_dict() for k, o in opts.items()},
                       "worlds": worlds.state_dict(),
                       "vars": {"upd": upd, "t": time.time() - t0, "life_ret": life_ret, "rets": rets,
                                "decisions": decisions, "surp_v": surp_v, "surp_n": surp_n, "r_count": r_count,
                                "r_mean": r_mean, "r_m2": r_m2, "h": h, "last_reset": last_reset, "trc": trc,
                                "ctx_hist": ctx_hist, "tonic": tonic, "frust_level": frust_level,
                                "frust_ema": frust_ema, "dual": dual, "norms": norms, "twitch": twitch,
                                "episodic": episodic, "lc_meters": lc_meters, "bursts": bursts, "progress": progress},
                       "rng": {"torch": torch.get_rng_state(),
                               "cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                               "np": rng.bit_generator.state, "gen": gen.get_state()}}
                torch.save(ck_, a.out / "resume.pt.tmp")
                os.replace(a.out / "resume.pt.tmp", resume_pt)  # whole or absent: a stop mid-save leaves the old one
                del ck_
                row_ = {"update": upd, "resume_saved": True, "steps": int(worlds.coverage[0].steps)}
            (a.out / "save.request").unlink(missing_ok=True)
            log.write(json.dumps(row_) + "\n")
            log.flush()
            print(json.dumps(row_), flush=True)
    if not a.uniform_policy:
        torch.save({"policy": net.state_dict(), "critic": critic.state_dict()}, a.out / "final.pt")
    rep = worlds.report()
    (a.out / "coverage.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"final": rep["mean"]}), flush=True)


if __name__ == "__main__":
    main()
