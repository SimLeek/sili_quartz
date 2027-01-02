"""A small zero- or LeCun-init agent living in persistent Craftax-Classic worlds, learning from intrinsic
rewards only (sili_quartz/agent/agent.py for the model, rewards and energy; sili_quartz/worlds/craftax.py for
the worlds and the coverage measures).

    python examples/craftax_agent.py --init lecun --out ~/results_data/craftax/RUN [--worlds 16] [--segment 32]
        [--seconds 7200] [--device cuda:0] [--silent]

One process, one agent, --worlds worlds stepped together, one stream each. The run alternates:
- acting, --segment decisions: each decision encodes the newest frame pair, re-runs the decoder over the
  segment so far from the carried state (the actor's energy: dose 1 x (wake_base + that world's frustration
  level)), samples an action per world (Twitch may force or block action columns while frustrated), steps
  every world once;
- learning on that segment: the decoder forward over the whole segment at the learner's dose (0.33), the
  rewards, the critic, one PPO step (with the predictor, health and energy terms), the frustration signal,
  then the encoder's step on the segment's frames (columns + energy outside Adam; the merger's JEPA + VICReg).
The last decision of each segment has no next state inside the segment and gets no policy update.

Logged per segment to OUT/log.jsonl; every --report-every segments the worlds' coverage (levels, tiles seen,
tiles walked / reachable on foot, actions performed, achievements, deaths). Shown (unless --silent): every
world's screen, tiled with 1-pixel borders, in the shared displayarray window.
"""

from __future__ import annotations

import argparse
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

from sili_quartz.agent.agent import DECISION_S, Agent, AgentSpec, StatePredictor, participation_ratio_np  # noqa: E402
from sili_quartz.energy.controllers import ENGAGEMENT_NEUTRAL, ProgressMeter, engagement  # noqa: E402
from sili_quartz.rl.actor_objective import Dual, EpisodicNovelty, RewardMix, participation_ratio  # noqa: E402
from sili_quartz.rl.critic import WarmCritic  # noqa: E402
from sili_quartz.rl.ctec import infonce, sample_futures  # noqa: E402
from sili_quartz.rl.ctec import mc_reward as ctec_mc  # noqa: E402
from sili_quartz.rl.twitch import FrustrationBursts, Twitch  # noqa: E402
from sili_quartz.resume import restore as snapshot_restore, snapshot  # noqa: E402
from sili_quartz.vision.column_encoder import EncoderSpec, clear_energy_logs  # noqa: E402
from sili_quartz.worlds.craftax import CraftaxWorlds  # noqa: E402
from sili_quartz.worlds.trap import TrappedWorlds  # noqa: E402
from sili_quartz.worlds.tiles import tile  # noqa: E402

DRIVES = ("energy", "episodic", "progress", "noop_dev", "ctec")


class RunningStd:
    """Running variance of every value seen (batched Welford); scale(x) = x / std (C-TeC's reward scaling)."""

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


def ppo_policy_loss(lp_new: torch.Tensor, lp_old: torch.Tensor, adv: torch.Tensor, chose: torch.Tensor,
                    eps: float = 0.2, dual_clip: float = 3.0) -> torch.Tensor:
    """PPO's clipped surrogate (Schulman et al. 2017) with dual-clip (Ye et al. 2020, Tianshou's dual_clip): for a
    negative advantage the surrogate is at least dual_clip * A, so an action the learner now likes far more than
    the actor did (the actor runs a higher energy dose than the learner) cannot scale the loss without bound.
    lp_old: the log-prob under the distribution the action was sampled from (Twitch's mask included);
    chose: 0 where the action was forced (no policy term). Mean over the chosen steps."""
    ratio = torch.exp(lp_new - lp_old)
    surr = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)
    surr = torch.where(adv < 0, torch.max(surr, dual_clip * adv), surr)
    return -(surr * chose).sum() / chose.sum().clamp(min=1.0)


def _rows(states: list, idx: torch.Tensor, n: int) -> list:
    """Energy states (each (n * width,) world-major, or None) for the worlds idx."""
    return [None if st is None or st.numel() % n else st.view(n, -1)[idx].reshape(-1).clone() for st in states]


def ctec_ppo(agent, energy, value_head, opt, params, Zs, PAs, carry_start, acts_t, logp_old, mask, chose, died, r,
             start_states, frac: float, seed: int, dose: float, n_tr: int, epochs: int = 4, minibatches: int = 8,
             gamma: float = 0.99, lam: float = 0.8, clip: float = 0.2, ent_w: float = 0.01, vf: float = 0.5,
             lr: float = 2e-4) -> dict:
    """--learner ctec: C-TeC's PPO (examples/craftax_ctec.py) on one segment. r (B, n_tr): the summed,
    normalized drives for transitions t -> t + 1. Each minibatch reruns the decoder on its worlds from the
    segment's start (its carry and the learner's energy rows), with gradients. mask (B, T, A): the actions Twitch
    blocked (masked as when acting); chose (B, T): 0 where Twitch forced the action (no policy term)."""
    B = Zs.shape[0]
    dones = torch.stack(died).float().T[:, :n_tr]  # (B, n_tr): the step's action ended the life
    with torch.no_grad():
        energy.enabled = False  # reading the values: no energy, no state advance
        h_all = agent.run(Zs, PAs, carry_start)["h"]
        energy.enabled = True
        v_all = value_head(h_all.float()).squeeze(-1)  # (B, T)
        adv = torch.zeros_like(r)
        run_ = torch.zeros(B, device=r.device)
        for t in reversed(range(n_tr)):
            live = 1.0 - dones[:, t]
            delta = r[:, t] + gamma * v_all[:, t + 1] * live - v_all[:, t]
            run_ = delta + gamma * lam * live * run_
            adv[:, t] = run_
        ret = adv + v_all[:, :n_tr]
    for g in opt.param_groups[:1] + opt.param_groups[2:]:
        g["lr"] = lr * frac
    energy.begin_step(seed=seed, at_rest=False)
    energy.step_seed = None  # minibatches differ in their worlds: no recompute snapshots
    energy.set_dose(cost_scale=dose, noise_scale=dose)
    energy.adapt_rates, energy.trace_sites = False, None
    per = B // minibatches
    stats = []
    for _ in range(epochs):
        perm = torch.randperm(B, device=r.device)
        for k in range(minibatches):
            idx = perm[k * per:(k + 1) * per]
            energy.states = _rows(start_states, idx, B)
            o = agent.run(Zs[idx], PAs[idx], None if carry_start is None else carry_start.select(idx))
            lg = o["logits"][:, :n_tr].float().masked_fill(mask[idx, :n_tr], -1e9)
            v = value_head(o["h"][:, :n_tr].float()).squeeze(-1)
            dist = torch.distributions.Categorical(logits=lg)
            ratio = (dist.log_prob(acts_t[idx, :n_tr]) - logp_old[idx, :n_tr]).exp()
            ad = adv[idx]
            ad = (ad - ad.mean()) / (ad.std() + 1e-8)
            ch = chose[idx, :n_tr]
            pg = (-torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad) * ch).sum() / ch.sum().clamp(min=1.0)
            vo = v_all[idx, :n_tr]
            v_c = vo + (v - vo).clamp(-clip, clip)
            vl = 0.5 * torch.max((v - ret[idx]).pow(2), (v_c - ret[idx]).pow(2)).mean()
            ent = dist.entropy().mean()
            loss = pg + vf * vl - ent_w * ent
            opt.zero_grad(set_to_none=True)
            if bool(torch.isfinite(loss)):
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if math.isfinite(gn):
                    opt.step()
                stats.append((float(pg), float(vl), float(ent), gn))
            del o, lg, v, v_c, dist, ratio, pg, vl, ent, loss  # a skipped step's graph is not kept into the next
    energy.end_step()
    s = np.mean(stats, 0) if stats else [float("nan")] * 4
    return {"swap_pg": round(float(s[0]), 4), "swap_v": round(float(s[1]), 4), "swap_entropy": round(float(s[2]), 4),
            "swap_gn": round(float(s[3]), 3), "swap_lr": lr * frac}


def to_tensor(frames: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", choices=("zero", "lecun"), required=True)
    ap.add_argument("--out", type=Path, required=True, help="run directory (log.jsonl, checkpoints)")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--segment", type=int, default=32, help="decisions per acting / learning cycle")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--segments", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4, help="decoder and heads (Adam)")
    ap.add_argument("--enc-lr", type=float, default=3e-4, help="encoder blocks and merger (Adam)")
    ap.add_argument("--energy-sgd", type=float, default=3e-3, help="the encoder's energy gradient, plain SGD")
    ap.add_argument("--enc-worlds", type=int, default=4,
                    help="worlds whose segment clips train the encoder each segment (random each time; all 16 "
                         "with the encoder's energy took ~11 GB, two runs ran the P40 out of memory)")
    ap.add_argument("--no-dig", action="store_true", help="the unchanged game: planted saplings are permanent")
    ap.add_argument("--dose", type=float, default=0.33, help="the learner's decoder energy dose")
    ap.add_argument("--actor-dose", type=float, default=1.0)
    ap.add_argument("--wake-base", type=float, default=0.002,
                    help="the actor's dose scale without frustration (frustration's level adds to it)")
    ap.add_argument("--reward", default=",".join(DRIVES[:4]),
                    help="drives, from " + ",".join(DRIVES) + "; ctec: C-TeC's reward on the decoder's columns "
                         "(agent.CtecHeads; its contrastive loss trains the decoder)")
    ap.add_argument("--gamma-cl", type=float, default=0.3, help="ctec: positive sampling and reward discount")
    ap.add_argument("--w-cl", type=float, default=1.0, help="ctec: the contrastive loss's weight")
    ap.add_argument("--no-decoder-energy", action="store_true",
                    help="the decoder's energy has no effect (no forced firing or shut-off, no energy gradients); "
                         "it still keeps its states. Pair with --w-health 0 for no energy health at all")
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--ppo-eps", type=float, default=0.2)
    ap.add_argument("--dual-clip", type=float, default=3.0, help="dual-clip PPO's bound for negative advantages "
                                                                    "(Ye et al. 2020; their c = 3)")
    ap.add_argument("--entropy-w", type=float, default=0.0,
                    help="our learner's entropy bonus (PPO's usual 0.01), on the distribution the action is sampled "
                         "from (Twitch's mask included), as --learner ctec has it")
    ap.add_argument("--learner", choices=("agent", "ctec"), default="agent",
                    help="ctec: C-TeC's PPO in place of ours (examples/craftax_ctec.py's settings): each drive over "
                         "its running std, summed (no RewardMix); a value head with GAE; 4 epochs x 8 minibatches "
                         "of whole worlds per segment; entropy 0.01, value 0.5 (clipped), advantages normalized "
                         "per minibatch; the decoder's lr from 2e-4 annealed to 0 over --segments. No frustration "
                         "bursts (they read the warm critic's advantages)")
    ap.add_argument("--w-health", type=float, default=1.0)
    ap.add_argument("--w-pred", type=float, default=1.0)
    ap.add_argument("--twitch-rate", type=float, default=10.0)
    ap.add_argument("--no-twitch", action="store_true", help="no Twitch: actions are the policy's own samples")
    ap.add_argument("--tonic", action="store_true",
                    help="the tonic floor (bend_proofs/escape_drive; the Minecraft actor's --tonic, LC tonic mode): "
                         "each world's twitch drive and energy wake get (E0 - engagement) / E0 in [0, 1], engagement "
                         "from the self-predictor's learning progress over 10 and 100 decisions, so twitches never stop "
                         "while nothing is learned (frustration bursts alone fade: a stuck agent can stay stuck)")
    ap.add_argument("--twitch-hold-s", type=float, default=6.0)
    ap.add_argument("--novelty-layer", type=int, default=2)
    ap.add_argument("--report-every", type=int, default=10, help="segments between coverage reports")
    ap.add_argument("--checkpoint-every", type=float, default=1800.0)
    ap.add_argument("--old-gpu", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--silent", action="store_true")
    ap.add_argument("--trap-every", type=int, default=0,
                    help="a chat trap (sili_quartz/worlds/trap.py) about every N decisions per world (0: none)")
    ap.add_argument("--trap-timeout", type=int, default=1000)
    ap.add_argument("--resume", type=Path, default=None, help="start from a finished run's final.pt (a trap test)")
    ap.add_argument("--frozen", action="store_true", help="every learning rate 0: the resumed model as it is")
    ap.add_argument("--show-every", type=int, default=2, help="decisions between display frames")
    a = ap.parse_args()
    if a.frozen:  # before any optimizer is built
        a.lr = a.enc_lr = a.energy_sgd = 0.0
    drives = [d for d in a.reward.split(",") if d]
    assert set(drives) <= set(DRIVES), a.reward
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    old = a.old_gpu == "on" or (a.old_gpu == "auto" and dev.type == "cuda"
                                and torch.cuda.get_device_capability(dev) < (8, 0))
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "log.jsonl", "a")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n")

    worlds = CraftaxWorlds(a.worlds, seed=a.seed, dig_saplings=not a.no_dig)
    if a.trap_every:
        worlds = TrappedWorlds(worlds, a.trap_every, a.trap_timeout, seed=a.seed)
    B, T = a.worlds, a.segment
    enc_spec, spec = EncoderSpec(), AgentSpec(n_actions=worlds.n_actions, noop=worlds.noop)
    agent = Agent(enc_spec, spec, a.init, a.seed, old_gpu=old, ctec="ctec" in drives).to(dev)
    enc_params = [p for n, p in agent.encoder.model.named_parameters()] + list(agent.jepa.parameters())
    ctec_heads = agent.ctec
    ctec_gen = torch.Generator().manual_seed(a.seed)
    dec_params = (list(agent.decoder.parameters()) + list(agent.inp.parameters()) + list(agent.act_emb.parameters())
                  + [agent.query] + list(agent.policy.parameters()) + list(agent.predict.parameters())
                  + (list(ctec_heads.parameters()) if ctec_heads is not None else []))
    opt_enc = torch.optim.AdamW(enc_params, lr=a.enc_lr, weight_decay=0.0)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        agent.load_state_dict(ck["agent"])
    critic = WarmCritic(spec.width, ["energy"], a.gamma).to(dev)
    if a.resume:
        critic.load_state_dict(ck["critic"])
    swap = a.learner == "ctec"
    assert not swap or a.segments, "--learner ctec anneals its lr over --segments"
    value_head = nn.Linear(spec.width, 1).to(dev)
    if a.init == "zero":
        nn.init.zeros_(value_head.weight)
    nn.init.zeros_(value_head.bias)
    if a.resume and "value_head" in ck:
        value_head.load_state_dict(ck["value_head"])
    norms = {d: RunningStd() for d in drives}
    swap_lr = 0.0 if a.frozen else 2e-4
    opt_dec = torch.optim.AdamW([{"params": dec_params, "lr": swap_lr if swap else a.lr},
                                 {"params": list(critic.parameters()), "lr": 1e-3}]
                                + ([{"params": list(value_head.parameters()), "lr": swap_lr}] if swap else []),
                                weight_decay=0.0)
    selfpred = StatePredictor(spec.width, spec.layers, seed=a.seed).to(dev)
    window = int(round(1.0 / (1.0 - a.gamma)))
    progress = [ProgressMeter(windows=(window,)) for _ in range(B)]
    lc_meters = [ProgressMeter(windows=(10, 100)) for _ in range(B)] if a.tonic else []
    tonic = np.zeros(B)  # each world's tonic level, set after each segment
    episodic = [EpisodicNovelty() for _ in range(B)]
    mix, dual = RewardMix(), Dual(two_sided=True)
    bursts = [FrustrationBursts() for _ in range(B)]
    twitch = [Twitch([[j] for j in range(spec.n_actions)], a.twitch_rate, a.twitch_hold_s, seed=a.seed * 101 + b)
              for b in range(B)]
    frust_level, frust_ema = np.zeros(B), [None] * B
    energy = agent.energy
    energy.effects = not a.no_decoder_energy
    n_sites = len(energy.sites)
    dec_sites = {i for i, s_ in enumerate(energy.sites) if s_.kind != "head"}  # the energy reward's sites
    n_layers = spec.layers
    mid_w = {i: math.sin(math.pi * (energy.sites[i].layer + 0.5) / n_layers) for i in dec_sites}  # middle layers weighted
    actor_states, learner_states = [None] * n_sites, [None] * n_sites
    surp_v, surp_n = None, 0

    shown = None
    if not a.silent or os.environ.get("QUEUE_SHOW") == "1":  # the runner turns it on per host (run --hosts env)
        from displayarray import StreamDisplay  # moderngl branch
        try:
            shown = StreamDisplay(a.out.name, shared=True)
        except TypeError:
            shown = StreamDisplay(a.out.name)
    show_buf: list = []

    prev_frame = cur_frame = to_tensor(worlds.frames, dev)
    prev_action = torch.full((B,), spec.n_actions, dtype=torch.long, device=dev)  # none yet
    carry = None
    seg, decisions, t0, last_ckpt = 0, 0, time.time(), time.time()
    # A save request mid-run (touch <out>/save.request; run_queue.py save NAME) writes <out>/resume.pt after the
    # segment (sili_quartz/resume.py: the models' whole state, the optimizers, every meter, the worlds, the RNGs).
    # Started again with the same command, the run continues from it (renamed resume.loaded.pt once loaded, so a
    # later start does not reuse it).
    resume_pt = a.out / "resume.pt"
    roots = {"agent": agent, "critic": critic, "value_head": value_head, "selfpred": selfpred}
    keep = ("seg", "decisions", "progress", "lc_meters", "tonic", "episodic", "mix", "dual", "bursts", "twitch",
            "frust_level", "frust_ema", "norms", "actor_states", "learner_states", "surp_v", "surp_n",
            "prev_frame", "cur_frame", "prev_action", "carry", "opt_enc", "opt_dec")
    if resume_pt.exists() and not a.resume:
        assert not a.trap_every, "the traps' state is not in resume.pt"
        loc = locals()
        saved, cont = snapshot_restore(resume_pt, roots, {k: loc[k] for k in keep}, dev)
        (seg, decisions, progress, lc_meters, tonic, episodic, mix, dual, bursts, twitch, frust_level, frust_ema,
         norms, actor_states, learner_states, surp_v, surp_n, prev_frame, cur_frame, prev_action, carry, opt_enc,
         opt_dec) = (saved[k] for k in keep)
        del loc, saved
        worlds.load_state_dict(cont["worlds"])
        torch.set_rng_state(cont["rng"]["torch"])
        if cont["rng"]["cuda"] is not None and dev.type == "cuda":
            torch.cuda.set_rng_state(cont["rng"]["cuda"], dev)
        rng.bit_generator.state = cont["rng"]["np"]
        ctec_gen.set_state(cont["rng"]["gen"])
        t0 = time.time() - cont["t"]
        del cont
        resume_pt.rename(a.out / "resume.loaded.pt")
        log.write(json.dumps({"continued_from_seg": seg, "decisions": decisions}) + "\n")
        log.flush()
        print(json.dumps({"continued_from_seg": seg}), flush=True)

    def save_resume(loc: dict) -> dict:  # loc: main's locals() at the end of a segment
        if a.trap_every:
            return {"seg_saved": seg, "resume_saved": False, "why": "not supported with --trap-every"}
        snapshot(resume_pt, roots, {k: loc[k] for k in keep}, {
            "worlds": worlds.state_dict(), "t": time.time() - t0,
            "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                    "np": rng.bit_generator.state, "gen": ctec_gen.get_state()}})
        return {"seg_saved": seg, "resume_saved": True, "decisions": decisions}

    def save(path: Path) -> None:
        torch.save({"agent": agent.state_dict(), "critic": critic.state_dict(), "value_head": value_head.state_dict(),
                    "enc_spec": vars(enc_spec),
                    "spec": vars(spec), "init": a.init, "segment": seg, "decisions": decisions,
                    }, path)

    while (not a.seconds or time.time() - t0 < a.seconds) and (not a.segments or seg < a.segments):
        t_seg = time.time()
        carry_start = carry  # the segment starts here for the actor and the learner alike
        # ---- acting ----------------------------------------------------------------------------------
        energy.states = actor_states
        energy.begin_step(seed=a.seed * 1_000_003 + seg, at_rest=False)
        energy.set_dose(cost_scale=a.actor_dose, noise_scale=a.actor_dose)
        dm = torch.tensor(a.wake_base + frust_level + tonic, dtype=torch.float32, device=dev)
        for s_ in energy.sites:
            s_.dose_mult = dm
        energy.adapt_rates = False
        energy.trace_sites = None
        clip = [prev_frame, cur_frame]
        Z, PA, ACT, LOGP, DIED, MASK, FORCED = [], [], [], [], [], [], []
        forced = blocked = 0
        n_eff = n_died = n_dug = 0
        for t in range(T):
            with torch.no_grad():  # the decoder's losses never train the encoder (opt_enc clears those grads)
                Z.append(agent.encode_now(clip[-2], clip[-1]))
                PA.append(prev_action)
                out = agent.run(torch.stack(Z, 1), torch.stack(PA, 1), carry_start)
            logits = out["logits"][:, -1].float().cpu()
            acts = torch.empty(B, dtype=torch.long)
            # Twitch: invalid-action masking (Huang & Ontanon 2020), as craftax_ctec.py: the actions it blocked
            # are masked for the actor and the learner alike, so the PPO ratio is against the distribution the
            # action was sampled from; a forced action was not the policy's choice and trains no policy term
            masked = logits.clone()
            is_forced = torch.zeros(B, dtype=torch.bool)
            for b in range(B):
                if a.no_twitch:  # the policy's own sample: nothing blocked or forced
                    acts[b] = int(torch.multinomial(torch.softmax(logits[b], -1), 1, generator=None))
                    continue
                lg, take = twitch[b].adjust(logits[b].clone())
                masked[b] = lg
                if take is not None:
                    acts[b] = take
                    twitch[b].took(take)
                    forced += 1
                    is_forced[b] = True
                else:
                    acts[b] = int(torch.multinomial(torch.softmax(lg, -1), 1, generator=None))
                blocked += len(twitch[b].blocked)
                twitch[b].end_decision({int(acts[b]): 1.0}, DECISION_S, charge=True,
                                       scale=float(frust_level[b] + tonic[b]))
            mask = ~torch.isfinite(masked)
            LOGP.append(torch.log_softmax(logits.masked_fill(mask, -1e9), -1).gather(1, acts[:, None])[:, 0])
            MASK.append(mask.to(dev))
            FORCED.append(is_forced.to(dev))
            ACT.append(acts.to(dev))
            res = worlds.step(acts.numpy())
            n_eff += int(res["effective"].sum())
            n_died += int(res["died"].sum())
            DIED.append(torch.from_numpy(res["died"]).to(dev))
            n_dug += int(res["dug"].sum())
            clip.append(to_tensor(res["frames"], dev))
            prev_action = acts.to(dev)
            decisions += 1
            if shown is not None and decisions % a.show_every == 0:
                show_buf.append(tile(res["frames"], 1))  # scale 1: several runs share one window
        if shown is not None:  # one batch per rollout: StreamDisplay spreads it over the time to the next one
            if shown.exited():
                shown = None
            elif show_buf:
                shown.send(show_buf)
            show_buf = []
        actor_states = list(energy.states)
        carry = out["carry"].next()  # the stream the actor played: the next segment's start
        energy.end_step()
        for s_ in energy.sites:
            s_.dose_mult = None
        t_act = time.time() - t_seg

        # ---- learning: decoder -----------------------------------------------------------------------
        Zs, PAs = torch.stack(Z, 1), torch.stack(PA, 1)
        acts_t, logp_old = torch.stack(ACT, 1), torch.stack(LOGP, 1).to(dev)
        mask_t, chose = torch.stack(MASK, 1), (~torch.stack(FORCED, 1)).float()  # (B, T, A), (B, T)
        frames = torch.stack(clip, 1)  # (B, T + 2, 3, H, W): f_{-1}, f_0 .. f_T
        ls_start = [None if x is None else x.clone() for x in learner_states]  # --learner ctec reruns from here
        energy.states = learner_states
        energy.begin_step(seed=a.seed * 1_000_003 + seg + 500_000_000, at_rest=False)
        energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
        energy.adapt_rates = True
        energy.trace_sites, energy.trace_mode, energy.trace_rows = dec_sites, "setpoint", True
        energy.trace, energy.trace_signed = {}, {}
        out = agent.run(Zs, PAs, carry_start)
        learner_states = list(energy.states)
        h, logits = out["h"], out["logits"]
        per_drive: dict[str, torch.Tensor] = {}
        n_tr = T - 1  # transitions t -> t + 1 inside the segment
        if "energy" in drives and energy.trace:
            per_dec = agent.per_decision
            d_ = sum(mid_w[i] * tr.reshape(T, per_dec, B)[:, 1:-1].mean(1) for i, tr in energy.trace.items())
            d_ = (d_ / sum(mid_w.values())).T  # (B, T)
            per_drive["energy"] = (d_[:, :-1] - d_[:, 1:]).float()
        if "episodic" in drives:
            reps = out["frame_layers"][a.novelty_layer].detach()  # (B, T, w)
            nov = [episodic[b](reps[b, 1:], list(range(decisions - T + 1, decisions))) for b in range(B)]
            per_drive["episodic"] = torch.tensor(nov, device=dev, dtype=torch.float32)
        err = None
        if "progress" in drives or a.tonic:  # one self-predictor step per segment, shared
            ql = out["q_layers"].detach()
            err = selfpred.step(ql[:, :, :-1].reshape(ql.shape[0], -1, ql.shape[-1]),
                                ql[:, :, 1:].reshape(ql.shape[0], -1, ql.shape[-1])).reshape(B, n_tr)
        if a.tonic:  # LC tonic mode per world, held through the next segment
            for b in range(B):
                for t in range(n_tr):
                    lc_meters[b].update(float(err[b, t]))
                u_long = lc_meters[b].utility(100)
                eng = engagement(lc_meters[b].utility(10) - u_long * (10 / 100) ** 1.5, u_long)
                tonic[b] = min(1.0, max(0.0, (ENGAGEMENT_NEUTRAL - eng) / ENGAGEMENT_NEUTRAL))
        if "progress" in drives:
            prog = torch.zeros(B, n_tr)
            for b in range(B):
                for t in range(n_tr):
                    progress[b].update(float(err[b, t]))
                    prog[b, t] = progress[b].progress(window)
            per_drive["progress"] = prog.to(dev)
        loss_cl, cl_acc = None, None
        if "ctec" in drives:
            # phi: the query's depth-averaged column + the action; psi: a decision's depth-averaged frame column
            p_, q_ = ctec_heads.encode(out["q_layers"].mean(0), agent.act_emb(acts_t), out["frame_layers"].mean(0))
            p_, q_ = p_.transpose(0, 1), q_.transpose(0, 1)  # (T, B, d)
            dones = torch.stack(DIED).float()  # (T, B)
            fut = sample_futures(dones, a.gamma_cl, ctec_gen)
            qf = q_.gather(0, fut[..., None].expand(-1, -1, q_.shape[-1]))
            loss_cl, cl_acc = infonce(p_.flatten(0, 1), qf.flatten(0, 1), ctec_heads.log_temp)
            per_drive["ctec"] = ctec_mc(p_.detach(), q_.detach(), dones, a.gamma_cl).T[:, :n_tr].float()
        targets = agent.next_targets(frames[:, 2:])  # f_1 .. f_T, (B, T, tokens, values)
        P_a = agent.predict_next(h, acts_t)
        loss_pred = (P_a - targets).pow(2).mean()
        with torch.no_grad():
            res_ = (P_a - targets).pow(2).mean((0, 1))
            surp_n += 1
            alpha = max(1.0 / surp_n, 0.01)
            surp_v = res_.clone() if surp_v is None else (1 - alpha) * surp_v + alpha * res_
            if "noop_dev" in drives and surp_n > 2:
                P_0 = agent.predict_next(h[:, :-1], torch.full_like(acts_t[:, :-1], spec.noop))
                per_drive["noop_dev"] = 0.5 * ((targets[:, :-1] - P_0).pow(2) / surp_v.clamp(min=1e-6)).sum((-1, -2))
        loss_pg = torch.zeros((), device=dev)
        adv_t, critic_loss, critic_info = None, None, {}
        log_ratio_max = ent_masked_v = None
        r_swap = None
        if swap and per_drive and len(per_drive) == len(drives):  # C-TeC's learner: rewards for the PPO below
            r_swap = sum(norms[k].scale(v.float()) for k, v in per_drive.items())  # (B, n_tr)
        elif per_drive and len(per_drive) == len(drives):
            flat = {k: {i: float(v) for i, v in enumerate(t_.reshape(-1).tolist())} for k, t_ in per_drive.items()}
            mixed = mix(flat)
            r = torch.tensor([mixed[i] for i in range(B * n_tr)]).reshape(B, n_tr)
            losses, adv_t = [], torch.zeros(B, n_tr)
            for b in range(B):
                l_, adv_b, critic_info = critic.step(h[b].detach().float(), {"energy": {t: float(r[b, t]) for t in range(n_tr)}})
                if l_ is not None:
                    losses.append(l_)
                for t, v in adv_b.items():
                    adv_t[b, t] = v
            critic_loss = torch.stack(losses).mean() if losses else None
            adv_d = adv_t.to(dev)
            lg_new = logits[:, :n_tr].float().masked_fill(mask_t[:, :n_tr], -1e9)
            lp_all = torch.log_softmax(lg_new, -1)
            lp_new = lp_all.gather(2, acts_t[:, :n_tr, None])[..., 0]
            ch = chose[:, :n_tr]
            loss_pg = ppo_policy_loss(lp_new, logp_old[:, :n_tr], adv_d, ch, a.ppo_eps, a.dual_clip)
            ent_masked = -(lp_all.exp() * lp_all).sum(-1).mean()
            if a.entropy_w:
                loss_pg = loss_pg - a.entropy_w * ent_masked
            with torch.no_grad():
                ent_masked_v = round(float(ent_masked), 4)
                lr_ = (lp_new - logp_old[:, :n_tr])[ch > 0]
                log_ratio_max = float(lr_.abs().max()) if lr_.numel() else 0.0
        pr = torch.stack([participation_ratio(out["mid"][b]) for b in range(B)]).mean()
        # PR is 0 / 0 while the layer outputs nothing (zero init, before energy breaks the symmetry): no health
        # term then, and the dual's floor is set from defined readings only
        pr_ok = bool(torch.isfinite(pr)) and float(pr) >= 1.0
        loss_h = dual.penalty(pr) if pr_ok else torch.zeros((), device=dev)
        loss = loss_pg + a.w_health * loss_h + a.w_pred * loss_pred
        if loss_cl is not None:
            loss = loss + a.w_cl * loss_cl
        if critic_loss is not None:
            loss = loss + critic_loss
        opt_dec.zero_grad(set_to_none=True)
        skipped = not bool(torch.isfinite(loss))
        gn_dec = float("nan")
        if not skipped:
            loss.backward()
            gn_dec = float(torch.nn.utils.clip_grad_norm_(dec_params, 1.0))
            if math.isfinite(gn_dec):
                opt_dec.step()
            else:
                skipped = True
        if pr_ok:
            dual.update(float(pr.detach()))
        with torch.no_grad():  # the log row's numbers, then nothing of this step's graph outlives it
            ent_v = float(-(torch.softmax(logits, -1) * torch.log_softmax(logits, -1)).sum(-1).mean())
            loss_pg_v, loss_pred_v, pr_v = float(loss_pg), float(loss_pred), float(pr)
            loss_cl_v = None if loss_cl is None else float(loss_cl)
        out = h = logits = P_a = targets = loss = loss_pg = loss_h = loss_cl = loss_pred = critic_loss = pr = None
        lp_new = lp_all = ent_masked = lg_new = p_ = q_ = qf = losses = l_ = None
        energy.trace, energy.trace_signed = {}, {}
        e_aux, e_kl = energy.aux_loss(), energy.kl_loss()
        forced_share = energy.forced_share()
        energy.end_step()
        energy.trace_sites = None
        swap_info = {}
        if r_swap is not None:
            swap_info = ctec_ppo(agent, energy, value_head, opt_dec, dec_params + list(value_head.parameters()),
                                 Zs, PAs, carry_start, acts_t, logp_old, mask_t, chose, DIED, r_swap, ls_start,
                                 frac=max(0.0, 1.0 - seg / a.segments), seed=a.seed * 1_000_003 + seg + 750_000_000,
                                 dose=a.dose, n_tr=n_tr, lr=swap_lr)
        # frustration: each world's advantage, 10-decision average, while the critic predicts
        beta = float(critic.beta("energy"))
        frustrated = 0
        if adv_t is not None:
            for b in range(B):
                for t in range(n_tr):
                    v = float(adv_t[b, t])
                    frust_ema[b] = v if frust_ema[b] is None else 0.9 * frust_ema[b] + 0.1 * v
                f_ = beta > 0.5 and frust_ema[b] < -0.69
                frustrated += f_
                frust_level[b], _ = bursts[b].update(f_, decisions * DECISION_S, trigger=frust_ema[b])

        # ---- learning: encoder (columns + energy outside Adam; merger JEPA + VICReg) ---------------------
        enc_e = agent.encoder.energy
        clear_energy_logs(enc_e)
        pick = torch.from_numpy(rng.choice(B, size=min(a.enc_worlds, B), replace=False)).to(dev)
        col_loss, merger_loss, enc_stats = agent.encoder_losses(frames[pick])
        opt_enc.zero_grad(set_to_none=True)
        enc_e.inject = False
        (col_loss + merger_loss).backward(retain_graph=True)
        task = [p.grad for p in enc_params]
        for p in enc_params:
            p.grad = None
        enc_e.inject = True
        ((col_loss + merger_loss) * 0.0).backward()
        e_grads = [p.grad for p in enc_params]
        for p, g in zip(enc_params, task):
            p.grad = g
        gn_enc = float(torch.nn.utils.clip_grad_norm_(enc_params, 1.0))
        opt_enc.step()
        with torch.no_grad():
            for p, g in zip(enc_params, e_grads):
                if g is not None:
                    p.add_(g, alpha=-a.energy_sgd)

        prev_frame, cur_frame = clip[-2], clip[-1]
        seg += 1
        row = {"seg": seg, "decisions": decisions, "t": round(time.time() - t0, 1),
               "act_s": round(t_act, 2), "learn_s": round(time.time() - t_seg - t_act, 2),
               "effective": round(n_eff / (B * T), 4), "died": n_died, "dug": n_dug, "forced": forced, "blocked": blocked,
               "loss_pg": round(loss_pg_v, 4), "loss_pred": round(loss_pred_v, 5), "log_ratio_max": log_ratio_max,
               "pr": round(pr_v, 3), "dec_step_skipped": skipped, "lam": round(dual.lam, 4), "gn_dec": round(gn_dec, 3),
               "gn_enc": round(gn_enc, 3), "col_loss": round(float(col_loss), 5),
               "merger_loss": round(float(merger_loss), 4), **{k: round(v, 4) for k, v in enc_stats.items()},
               "tokens_pr": round(participation_ratio_np(Zs.reshape(-1, Zs.shape[-1])[:4096].float()), 2),
               "entropy": round(ent_v, 4), "entropy_masked": ent_masked_v,
               "actions": np.bincount(acts_t.reshape(-1).cpu().numpy(), minlength=spec.n_actions).tolist(),
               "energy_forced": round(forced_share, 5),
               "energy_aux": None if e_aux is None else round(float(e_aux), 4),
               "energy_kl": None if e_kl is None else round(float(e_kl), 4),
               "gpu_gib": round(torch.cuda.max_memory_allocated(dev) / 2**30, 3) if dev.type == "cuda" else 0,
               "frustrated": frustrated, "frust_level": round(float(frust_level.mean()), 4), "beta": round(beta, 4),
               "tonic": round(float(tonic.mean()), 4),
               **{f"reward_{k}": round(float(v.mean()), 4) for k, v in per_drive.items()},
               **({"ctec_loss": round(loss_cl_v, 4), "ctec_acc": round(cl_acc, 4),
                   "ctec_temp": round(float(ctec_heads.log_temp.exp()), 4)} if loss_cl_v is not None else {}),
               **{f"critic_{k}": v for k, v in critic_info.get("energy", {}).items()},
               **swap_info}
        if seg % a.report_every == 0 or seg == 1:
            row["coverage"] = worlds.report()["mean"]
        log.write(json.dumps(row) + "\n")
        log.flush()
        if seg <= 3 or seg % 10 == 0:
            print(json.dumps({k: row[k] for k in ("seg", "decisions", "act_s", "learn_s", "effective", "loss_pred",
                                                  "col0_vs_copy", "entropy") if k in row}
                             | ({"coverage": row["coverage"]} if "coverage" in row else {})), flush=True)
        if time.time() - last_ckpt > a.checkpoint_every:
            last_ckpt = time.time()
            save(a.out / f"seg_{seg:06d}.pt")
        if (a.out / "save.request").exists():
            row_ = save_resume(locals())
            (a.out / "save.request").unlink(missing_ok=True)
            log.write(json.dumps(row_) + "\n")
            log.flush()
            print(json.dumps(row_), flush=True)
    save(a.out / "final.pt")
    rep = worlds.report()
    (a.out / "coverage.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"final": rep["mean"]}), flush=True)


if __name__ == "__main__":
    main()
