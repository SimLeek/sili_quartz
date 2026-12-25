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
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sili_quartz.rl.ctec import infonce, sample_futures  # noqa: E402
from sili_quartz.rl.ctec import mc_reward as ctec_mc  # noqa: E402
from sili_quartz.worlds.craftax import CraftaxWorlds  # noqa: E402


def _orth(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCriticRNN(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, size: int = 512):
        super().__init__()
        self.size = size
        self.emb = _orth(nn.Linear(obs_dim, size), math.sqrt(2))
        self.gru = nn.GRUCell(size, size)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.xavier_normal_(self.gru.weight_ih)  # flax GRUCell: lecun-normal input, orthogonal recurrent
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        self.actor = nn.Sequential(_orth(nn.Linear(size, size), 2.0), nn.ReLU(), _orth(nn.Linear(size, size), 2.0),
                                   nn.ReLU(), _orth(nn.Linear(size, n_actions), 0.01))
        self.critic = nn.Sequential(_orth(nn.Linear(size, size), 2.0), nn.ReLU(), _orth(nn.Linear(size, size), 2.0),
                                    nn.ReLU(), _orth(nn.Linear(size, 1), 1.0))

    def forward(self, obs: torch.Tensor, resets: torch.Tensor, h: torch.Tensor):
        """obs (T, B, D), resets (T, B) bool (a new life starts at this step), h (B, size) ->
        logits (T, B, A), values (T, B), h after, the GRU outputs y (T, B, size)."""
        x = F.relu(self.emb(obs))
        ys = []
        for t in range(x.shape[0]):
            h = torch.where(resets[t, :, None], torch.zeros_like(h), h)
            h = self.gru(x[t], h)
            ys.append(h)
        y = torch.stack(ys)
        return self.actor(y), self.critic(y).squeeze(-1), h, y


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
    ap.add_argument("--method", choices=("ctec", "frozen_target"), default="ctec", help="the intrinsic reward")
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
    a = ap.parse_args()
    assert a.worlds % a.minibatches == 0, "worlds split evenly between minibatches"
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    worlds = CraftaxWorlds(a.worlds, a.seed, dig_saplings=not a.no_dig)
    n, n_act = a.worlds, worlds.n_actions
    obs_dim = int(np.prod(worlds.frames.shape[1:]))
    net = ActorCriticRNN(obs_dim, n_act, a.layer_size).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    merged = a.critic == "columns"
    assert not merged or a.method == "ctec", "--critic columns is C-TeC's critic on the actor's own GRU"
    if merged:
        critic = ColumnHeads(a.layer_size, n_act).to(dev)
        opt.add_param_group({"params": list(critic.parameters())})
        copt = None
    else:
        critic = (TemporalCritic(obs_dim, n_act) if a.method == "ctec" else FrozenTargetNovelty(obs_dim)).to(dev)
        copt = torch.optim.Adam([p for p in critic.parameters() if p.requires_grad], lr=a.crl_lr, eps=1e-5)
    gen = torch.Generator().manual_seed(a.seed)
    r_count, r_mean, r_m2 = 0, 0.0, 0.0  # running mean / variance of the intrinsic reward (Welford, batched)
    n_updates = max(1, int(a.total_steps) // (a.num_steps * n))
    log = (a.out / "log.jsonl").open("w")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n")

    def obs_now() -> torch.Tensor:
        return torch.from_numpy(worlds.frames).to(dev).float().flatten(1) / 255.0

    h = torch.zeros(n, a.layer_size, device=dev)
    last_reset = torch.ones(n, dtype=torch.bool, device=dev)  # a life starts at the first step
    t0, upd, life_ret, rets = time.time(), 0, np.zeros(n), []
    while (not a.seconds or time.time() - t0 < a.seconds) and worlds.coverage[0].steps * n < a.total_steps:
        T = a.num_steps
        o_buf = torch.zeros(T, n, obs_dim, device=dev)
        y_buf = torch.zeros(T, n, a.layer_size, device=dev)  # the GRU's outputs while acting (--critic columns)
        g_buf, r_buf, d_buf, v_buf, lp_buf = (torch.zeros(T, n, device=dev) for _ in range(5))
        a_buf = torch.zeros(T, n, dtype=torch.long, device=dev)
        rs_buf = torch.zeros(T, n, dtype=torch.bool, device=dev)
        h0 = h.clone()
        hist = np.zeros(n_act, np.int64)
        died_n = 0
        for t in range(T):
            o = obs_now()
            if a.uniform_policy:
                act = torch.from_numpy(rng.integers(0, n_act, n)).to(dev)
            else:
                with torch.no_grad():
                    logits, v, h, y = net(o[None], last_reset[None], h)
                y_buf[t] = y[0]
                dist = torch.distributions.Categorical(logits=logits[0])
                act = dist.sample()
                v_buf[t], lp_buf[t] = v[0], dist.log_prob(act)
            out = worlds.step(act.cpu().numpy())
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
        row = {"update": upd, "steps": int(worlds.coverage[0].steps), "t": round(time.time() - t0, 1),
               "died": died_n, "game_reward": float(g_buf.sum() / n), "actions": hist.tolist()}
        if not a.uniform_policy:
            with torch.no_grad():
                _, last_v, _, _ = net(obs_now()[None], last_reset[None], h)
            nxt = torch.cat([o_buf[1:], obs_now()[None]])  # the observation each step's action led to
            if a.method == "ctec":
                raw = mc_reward(critic, y_buf if merged else o_buf, a_buf, d_buf, a.gamma_cl)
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
            fut = sample_futures(d_buf, a.gamma_cl, gen)
            adv, ret = gae(r_buf, v_buf, d_buf, last_v[0], a.gamma, a.gae_lambda)
            frac = max(0.0, 1.0 - upd / n_updates)
            for g in opt.param_groups:
                g["lr"] = a.lr * frac
            per = n // a.minibatches
            stats = []
            for _ in range(a.epochs):
                perm = torch.randperm(n, device=dev)
                for k in range(a.minibatches):
                    idx = perm[k * per:(k + 1) * per]
                    logits, v, _, y = net(o_buf[:, idx], rs_buf[:, idx], h0[idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    lp = dist.log_prob(a_buf[:, idx])
                    ratio = (lp - lp_buf[:, idx]).exp()
                    ad = adv[:, idx]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                    vo = v_buf[:, idx]
                    v_clip = vo + (v - vo).clamp(-a.clip, a.clip)
                    vl = 0.5 * torch.max((v - ret[:, idx]).pow(2), (v_clip - ret[:, idx]).pow(2)).mean()
                    ent = dist.entropy().mean()
                    loss = pg + a.vf * vl - a.ent * ent
                    if merged:  # the contrastive loss trains the actor's own trunk, in the same step
                        yf = y.gather(0, fut[:, idx, None].expand(-1, -1, y.shape[-1]))
                        cl, cacc = critic.loss(y.flatten(0, 1), a_buf[:, idx].flatten(), yf.flatten(0, 1))
                        loss = loss + a.w_cl * cl
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                    opt.step()
                    if merged:
                        pass
                    elif a.method == "ctec":
                        fo = o_buf[:, idx].gather(0, fut[:, idx, None].expand(-1, -1, obs_dim))
                        cl, cacc = critic.loss(o_buf[:, idx].flatten(0, 1), a_buf[:, idx].flatten(), fo.flatten(0, 1))
                    else:
                        cl, cacc = critic.error(nxt[:, idx].flatten(0, 1)).mean(), 0.0
                    if not merged:
                        copt.zero_grad(set_to_none=True)
                        cl.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad_norm)
                        copt.step()
                    stats.append((float(pg), float(vl), float(ent), float(gn), float(cl), cacc))
            s = np.mean(stats, 0)
            row.update(loss_pg=round(s[0], 4), loss_v=round(s[1], 4), entropy=round(s[2], 4), grad_norm=round(s[3], 3),
                       crl_loss=float(f"{s[4]:.4g}"), crl_acc=round(s[5], 4), crl_temp=round(float(critic.log_temp.exp()), 4) if a.method == "ctec" else None,
                       intrinsic_raw=float(f"{float(raw.mean()):.4g}"), intrinsic=round(float(r_buf.mean()), 4),
                       lr=a.lr * frac)
        row["life_game_return"] = float(np.mean(rets[-100:])) if rets else None  # evaluation only
        row["coverage"] = worlds.report()["mean"]
        log.write(json.dumps(row) + "\n")
        log.flush()
        if upd % 10 == 0:
            print(json.dumps({k: row[k] for k in ("update", "steps", "t", "entropy", "intrinsic_raw", "crl_acc",
                                                  "life_game_return", "coverage") if k in row}), flush=True)
        upd += 1
    if not a.uniform_policy:
        torch.save({"policy": net.state_dict(), "critic": critic.state_dict()}, a.out / "final.pt")
    rep = worlds.report()
    (a.out / "coverage.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"final": rep["mean"]}), flush=True)


if __name__ == "__main__":
    main()
