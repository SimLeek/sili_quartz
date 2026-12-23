"""Control runs for the Craftax agent: PPO-RNN on the game's reward (the Craftax paper's baseline), or a uniform
random policy, in the same persistent worlds with the same coverage measures as examples/craftax_agent.py.

    python examples/craftax_ppo_rnn.py --out runs/craftax_ppo [--random] [--total-steps 1e6] [--device cuda:0]

PPO-RNN is a torch port of Craftax_Baselines' ppo_rnn.py (Matthews et al. 2024, MIT), its defaults kept except
the number of worlds (16 here, as the agent; 1024 there) and the step budget (1M steps over all worlds, the
Craftax-1M budget; the learning-rate anneal runs over them): a dense layer (512, ReLU) on the flattened
observation, a GRU (512) reset at each death, actor and critic heads of two dense layers (512, ReLU) each;
orthogonal init (gains sqrt 2 for the embedding, 2 for hidden layers, 0.01 actor out, 1 critic out), biases 0;
64-step rollouts, 4 epochs of 8 minibatches (whole sequences, worlds split between minibatches), lr 2e-4
annealed linearly to 0, Adam eps 1e-5, gradient norm clipped at 1, gamma 0.99, GAE lambda 0.8, clip 0.2,
entropy 0.01, value 0.5, advantages normalized per minibatch. The original runs on Craftax's symbolic
observation; here it gets the same pixels as the agent (64 x 64 x 3, flattened, in [0, 1]).

Differences from the original's setting, shared with the agent: a death respawns the player in the same
world (the episode does not end; the GRU state and GAE still treat it as an episode boundary, and the game's
achievement flags reset so each life earns them again), there is no time limit, DO digs up saplings, and a
respawn clears hostile mobs (sili_quartz/worlds/craftax.py).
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
        logits (T, B, A), values (T, B), h after."""
        x = F.relu(self.emb(obs))
        ys = []
        for t in range(x.shape[0]):
            h = torch.where(resets[t, :, None], torch.zeros_like(h), h)
            h = self.gru(x[t], h)
            ys.append(h)
        y = torch.stack(ys)
        return self.actor(y), self.critic(y).squeeze(-1), h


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
    ap.add_argument("--random", action="store_true", help="uniform random actions, no learning")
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
        r_buf, d_buf, v_buf, lp_buf = (torch.zeros(T, n, device=dev) for _ in range(4))
        a_buf = torch.zeros(T, n, dtype=torch.long, device=dev)
        rs_buf = torch.zeros(T, n, dtype=torch.bool, device=dev)
        h0 = h.clone()
        hist = np.zeros(n_act, np.int64)
        died_n = 0
        for t in range(T):
            o = obs_now()
            if a.random:
                act = torch.from_numpy(rng.integers(0, n_act, n)).to(dev)
            else:
                with torch.no_grad():
                    logits, v, h = net(o[None], last_reset[None], h)
                dist = torch.distributions.Categorical(logits=logits[0])
                act = dist.sample()
                v_buf[t], lp_buf[t] = v[0], dist.log_prob(act)
            out = worlds.step(act.cpu().numpy())
            o_buf[t], a_buf[t], rs_buf[t] = o, act, last_reset
            r = torch.from_numpy(out["reward"]).to(dev)
            d = torch.from_numpy(out["died"]).to(dev)
            r_buf[t], d_buf[t] = r, d.float()
            last_reset = d
            hist += np.bincount(act.cpu().numpy(), minlength=n_act)
            life_ret += out["reward"]
            for i in np.nonzero(out["died"])[0]:
                rets.append(float(life_ret[i]))
                life_ret[i] = 0.0
            died_n += int(out["died"].sum())
        row = {"update": upd, "steps": int(worlds.coverage[0].steps), "t": round(time.time() - t0, 1),
               "died": died_n, "reward": float(r_buf.sum() / n), "actions": hist.tolist()}
        if not a.random:
            with torch.no_grad():
                _, last_v, _ = net(obs_now()[None], last_reset[None], h)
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
                    logits, v, _ = net(o_buf[:, idx], rs_buf[:, idx], h0[idx])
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
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                    opt.step()
                    stats.append((float(pg), float(vl), float(ent), float(gn)))
            s = np.mean(stats, 0)
            row.update(loss_pg=round(s[0], 4), loss_v=round(s[1], 4), entropy=round(s[2], 4), grad_norm=round(s[3], 3),
                       lr=a.lr * frac)
        row["life_return"] = float(np.mean(rets[-100:])) if rets else None
        row["coverage"] = worlds.report()["mean"]
        log.write(json.dumps(row) + "\n")
        log.flush()
        if upd % 10 == 0:
            print(json.dumps({k: row[k] for k in ("update", "steps", "t", "reward", "life_return", "coverage")
                              if k in row} | ({"entropy": row["entropy"]} if "entropy" in row else {})), flush=True)
        upd += 1
    if not a.random:
        torch.save(net.state_dict(), a.out / "final.pt")
    rep = worlds.report()
    (a.out / "coverage.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"final": rep["mean"]}), flush=True)


if __name__ == "__main__":
    main()
