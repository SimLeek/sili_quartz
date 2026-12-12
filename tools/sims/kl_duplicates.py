"""Simulation: do energy's KL priors make duplicate neurons die out? (the stochastic half of
bend_proofs/kl_duplicates, which settles the deterministic half)

    python tools/sims/kl_duplicates.py [--seeds 20] [--steps 3000] --out sim.json

A sparse autoencoder (24 units) learns 16 independent sparse features of mixed frequency, mixed
into 32 dimensions. More units than features, so reconstruction alone does not force duplicates
apart: what separates them is the prior (and noise). Four pairs of units start as exact duplicates
(same encoder row, same decoder column); energy-like noise on the pre-activations breaks the
symmetry. Arms: no prior, population KL (per input: the share of active units vs the density),
per-unit KL (per unit: its firing rate over the batch vs the density), both. Both priors use a
soft active count (sigmoid around a threshold), so they have a gradient. The KL functions are
energy.py's (population_kl, unit_kl, soft_active), so this tests the code the model runs.
Arm "energy": both priors from inside EnergyDynamics (p = 1 as on the pretrained model, dead zone,
fire / shut-off, energy noise; setpoint error off unless --reactivity, see run()), wrapping the hidden layer: does the prior still kill
duplicates inside the energy system, or do its gate and dead zone get in the way?

Measured on a held-out batch at checkpoints, per seed:
- planted_alive: share of the planted pairs whose activations still correlate > 0.9;
- dup_share: share of all unit pairs correlated > 0.9;
- recovered: features with a decoder column at cosine > 0.9 (is the code still good?);
- recon: reconstruction MSE.
Prediction (user, 2026-12-06): planted_alive falls toward 0 with a prior, stays up without.
"""

from __future__ import annotations

import argparse
import json
import statistics as st

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sili_quartz.energy.energy import EnergyDynamics, population_kl, soft_active, unit_kl  # noqa: E402

ARMS = ("none", "population", "unit", "both", "energy")


def data(gen, n, dic, freq):
    on = (torch.rand(n, len(freq), generator=gen) < freq).float()
    amp = 0.5 + torch.rand(n, len(freq), generator=gen)
    return (on * amp) @ dic


def run(arm: str, seed: int, steps: int, checkpoints: list[int], density: float = 0.1,
        w_kl: float = 0.05, noise: float = 0.05, units: int = 24, feats: int = 16, dim: int = 32,
        reactivity: float = 0.0, setpoint: float = 1.0, batch: int = 256, decay_div: float = 40.0,
        rare: float = 0.08, shift_every: int = 0, lr: float = 3e-3, act: str = "relu",
        wake: float | None = None) -> list[dict]:
    fn = torch.relu if act == "relu" else torch.nn.functional.silu
    g = torch.Generator().manual_seed(seed)
    dic = torch.nn.functional.normalize(torch.randn(feats, dim, generator=g), dim=1)
    freq = torch.tensor([0.4, 0.3, 0.25, 0.2] + [rare] * (feats - 4))  # a few frequent, most rare
    enc = (torch.randn(units, dim, generator=g) * 0.1).requires_grad_()
    b = torch.zeros(units, requires_grad=True)
    dec = (torch.randn(units, dim, generator=g) * 0.1).requires_grad_()
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    with torch.no_grad():
        for i, j in pairs:  # planted duplicates
            enc[j] = enc[i]
            dec[j] = dec[i]
    opt = torch.optim.Adam([enc, b, dec], lr=lr)
    # energy arm: both priors at w_kl from inside EnergyDynamics, dosed as the model's sites are
    # (energy_scan._dose_values): drive = cost * mean |h| (balanced, so a neuron at its mean neither
    # climbs to fire nor drains to shut off), decay = drive / 40, fire resets to zero, p = 1. The
    # mean |h| is tracked as the code trains. A fixed dose (the doctest's drive 0.15 against
    # |h| ~ 0.04 here) forces ~95% of outputs to the constant 2: no gradient, and duplicates
    # output the same constant, which tests the dose, not the prior. reactivity 0 by default here:
    # with setpoint 1, 0.01 per entry summed (2.56 per token today; reactivity is per token since
    # 2026-12-08) drove every activation to 0 within 500 steps (recon = data variance): balanced
    # energy sits near 0, below the setpoint, which reads as "too busy". --reactivity and --setpoint
    # sweep it (user: the setpoint can be lowered).
    cost = 0.5
    ed = EnergyDynamics(drive=1e-3, activation_cost=cost, precision=w_kl, density=density, p=1.0,
                        unit_precision=w_kl, fire_reset_to_zero=True, reactivity=reactivity, setpoint=setpoint,
                        fire_wake_gradient=wake, wake_seed=seed,
                        reactivity_limit=None,  # this sim measures the collapse on purpose
                        rng=torch.Generator().manual_seed(seed + 10_000))
    mean_h = None
    test = data(g, 2048, dic, freq)
    out = []
    for step in range(steps + 1):
        if step in checkpoints:
            with torch.no_grad():
                h = fn(test @ enc.T + b)
                hc = h - h.mean(0)
                sd = hc.norm(dim=0) + 1e-9
                c = (hc.T @ hc) / (sd[:, None] * sd[None, :])
                alive = sum(float(c[i, j]) > 0.9 for i, j in pairs) / len(pairs)
                iu = torch.triu_indices(units, units, 1)
                live = (h.std(0) > 1e-6)
                cv = c[iu[0], iu[1]][live[iu[0]] & live[iu[1]]]
                cos = torch.nn.functional.normalize(dec, dim=1) @ dic.T
                mass = h.sum(0)
                split = [round(float(mass[i] / (mass[i] + mass[j])), 4) if float(mass[i] + mass[j]) > 0 else None
                         for i, j in pairs]  # alpha: share of the pair's activation carried by its first unit
                out.append({"step": step, "planted_alive": alive, "alpha": split,
                            "pair_corr": [round(float(c[i, j]), 4) for i, j in pairs],
                            "dup_share": float((cv > 0.9).float().mean()) if len(cv) else 0.0,
                            "recovered": int((cos.max(0).values > 0.9).sum()),
                            "recon": float(((h @ dec - test) ** 2).mean()),
                            # capacity: fraction of variance unexplained, dead units (never on in the
                            # held-out batch), effective width = participation ratio of the units'
                            # activity covariance (duplicate and dead units add nothing)
                            "fvu": float(((h @ dec - test) ** 2).mean() / ((test - test.mean(0)) ** 2).mean()),
                            "dead": float((h.max(0).values <= 0).float().mean()),
                            # dead as in layer_diversity_probe (also for SiLU, never exactly 0): max |h| under
                            # 1% of the 90th-percentile unit's max (the median is 0 in a mostly dead layer)
                            "dead_rel": float((h.abs().amax(0) < 0.01 * torch.quantile(h.abs().amax(0), 0.9)).float().mean()),
                            "eff_width": float(torch.linalg.eigvalsh(hc.T @ hc).clamp_min(0).sum() ** 2
                                               / torch.linalg.eigvalsh(hc.T @ hc).clamp_min(0).pow(2).sum().clamp_min(1e-30))})
        if step == steps:
            break
        if shift_every and step and step % shift_every == 0:
            # non-stationary: a new feature dictionary (same frequencies); measured just before
            gs = torch.Generator().manual_seed(seed * 7919 + step)
            dic = torch.nn.functional.normalize(torch.randn(feats, dim, generator=gs), dim=1)
            test = data(gs, 2048, dic, freq)
        x = data(g, batch, dic, freq)
        pre = x @ enc.T + b
        pre = pre + noise * torch.randn(pre.shape, generator=g)  # energy-like noise breaks symmetry
        h = fn(pre)
        if arm == "energy":
            m = float(h.detach().abs().mean())
            mean_h = m if mean_h is None else 0.99 * mean_h + 0.01 * m
            ed.drive = max(cost * mean_h, 1e-6)
            ed.decay = ed.drive / decay_div
            ed.exploration = min(0.001, cost * mean_h / 4)
            h, aux, _ = ed(h)
        loss = ((h @ dec - x) ** 2).mean()
        act = soft_active(pre, 0.1, 0.05)  # soft active count (differentiable)
        if arm in ("population", "both"):
            loss = loss + w_kl * population_kl(act, density)   # per input: share of active units
        if arm in ("unit", "both"):
            loss = loss + w_kl * unit_kl(act, density)         # per unit: firing rate
        if arm == "energy":
            loss = loss + aux
        opt.zero_grad()
        loss.backward()
        opt.step()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--w-kl", type=float, default=0.05)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--reactivity", type=float, default=0.0,
                    help="energy arm: setpoint error weight per token (energy.REACTIVITY_DEFAULT = 0.03; 0 = off here)")
    ap.add_argument("--setpoint", type=float, default=1.0, help="energy arm: setpoint")
    ap.add_argument("--batch", type=int, default=256, help="tokens per step (T)")
    ap.add_argument("--units", type=int, default=24, help="hidden units (N)")
    ap.add_argument("--decay-div", type=float, default=40.0, help="energy arm: decay = drive / this (sets delta / c)")
    ap.add_argument("--dim", type=int, default=32, help="input dimensions")
    ap.add_argument("--feats", type=int, default=16, help="true features (4 frequent, the rest at --rare)")
    ap.add_argument("--rare", type=float, default=0.08, help="frequency of the rare features")
    ap.add_argument("--density", type=float, default=0.1, help="KL target density")
    ap.add_argument("--act", choices=("relu", "silu"), default="relu", help="activation before energy (the model: SiLU)")
    ap.add_argument("--wake", type=float, default=None, help="energy arm: fire_wake_gradient (forced firing teaches the unit)")
    ap.add_argument("--lr", type=float, default=3e-3, help="Adam learning rate (high: dying ReLUs)")
    ap.add_argument("--shift-every", type=int, default=0, help="new feature dictionary every k steps (0 = stationary)")
    ap.add_argument("--trace", action="store_true", help="checkpoint every 50 steps and keep each seed's pair alpha / corr")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cps = sorted(c for c in {0, 100, 300, 1000, a.steps // 2, a.steps} if c <= a.steps)
    if a.trace:
        cps = sorted(set(cps) | set(range(0, a.steps + 1, 50)))
    if a.shift_every:
        cps = sorted(set(cps) | set(range(0, a.steps + 1, a.shift_every)) | set(range(a.shift_every // 3, a.steps + 1, a.shift_every)))
    traces = {}
    res = {}
    for arm in a.arms.split(","):
        rows = [run(arm, s, a.steps, cps, w_kl=a.w_kl, noise=a.noise, reactivity=a.reactivity, setpoint=a.setpoint,
                    batch=a.batch, units=a.units, decay_div=a.decay_div, dim=a.dim, feats=a.feats, rare=a.rare,
                    density=a.density, shift_every=a.shift_every, lr=a.lr, act=a.act, wake=a.wake) for s in range(a.seeds)]
        if a.trace:
            traces[arm] = [[{k: r[k] for k in ("step", "alpha", "pair_corr")} for r in seed_rows] for seed_rows in rows]
        res[arm] = {}
        for k, cp in enumerate(cps):
            pts = [r[k] for r in rows]
            res[arm][cp] = {m: (round(st.mean(p[m] for p in pts), 4), round(st.pstdev(p[m] for p in pts), 4))
                            for m in ("planted_alive", "dup_share", "recovered", "recon", "fvu", "dead", "dead_rel", "eff_width")}
        print(arm, json.dumps(res[arm][a.steps]), flush=True)
    json.dump({"seeds": a.seeds, "steps": a.steps, "w_kl": a.w_kl, "noise": a.noise,
               "reactivity": a.reactivity, "setpoint": a.setpoint, "batch": a.batch, "units": a.units,
               "decay_div": a.decay_div, "dim": a.dim, "feats": a.feats, "rare": a.rare, "density": a.density,
               "shift_every": a.shift_every, "lr": a.lr, "act": a.act, "wake": a.wake, "checkpoints": cps, "results": res,
               **({"traces": traces} if a.trace else {})}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
