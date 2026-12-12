"""Simulation: which learning rates make energy's setpoint error help, and which make it harm?

    python tools/sims/setpoint_lr.py [--seeds 5] [--steps 3000] [--procs 8] --out sweep.json

Question (user, 2026-12-08): "any way to mathematically determine the harmful vs helpful lr for the
setpoint backprop?" Layer probe v3 (docs/results/2026-12-08-layer-waste-and-agency.md, 1b): with no
policy gradient the last block closed, worse at lr 1e-3 than at 5e-5 with the same setpoint error.

Derivation being tested. The setpoint error L_sp = r/2 sum_t,i dev^2, dev = E + drive - cost |h| -
setpoint, has curvature lambda ~ r T cost^2 |dh/dtheta|^2, so plain SGD on it is stable for
lr lambda < 2 (harmful lr ~ 1 / (r T)). Adam instead moves every parameter ~lr per step, so:
1. rho = |g_sp| / (|g_sp| + |g_task|) per parameter decides whose direction a step follows. Where
   the task gradient is ~0 (a layer the task does not train) rho ~ 1 at ANY r: r stops mattering.
2. Each step moves a unit's pre-activation by dz ~ lr |dz/dtheta|_1 (sign descent). Harm when
   dz / std(z) (the unit's own spread over inputs) approaches 1: a step moves the operating point
   farther than the inputs do, and a SiLU unit pushed shut stays shut.
Prediction: with Adam, closing (rarely-on units) tracks lr (and dz / std z) in the head-free layer,
not r; giving the setpoint its own plain-SGD update (mode "split": step = its gradient, so r is the
step size) removes the lr dependence.

Model: x (32 dims, 16 sparse features as in kl_duplicates) -> layer 1 (64 SiLU units, energy) ->
decoder 1 reconstructs x (the task) -> layer 2 (64 SiLU units, energy) -> decoder 2 reconstructs x
with weight --head (0 = layer 2 gets no task gradient, as the last block with --w-pg 0). Energy:
EnergyDynamics with the measured defaults (both KLs, wake gradient), p = 1, dosed as kl_duplicates'
energy arm. The setpoint error is computed here from the energy before the call (as energy.py does,
less the exploration noise) so the two modes differ only in the update path:
- adam: task + KL + wake + setpoint, one AdamW step;
- split: task + KL + wake through AdamW; then theta -= g_sp (plain SGD, step size r). No optimizer
  state, but a second backward through the weights.
- bias: the weights never see the setpoint error; it moves a per-unit offset on the pre-activation
  (intrinsic plasticity: the unit shifts its own threshold), in closed form from the layer's own
  term, o_i -= sum_t r dev (-cost sign(h) silu'(z)). No backward, no optimizer state, one vector per
  layer (the user, 2026-12-08: keep it as cheap as possible in compute and memory).
- local: the setpoint error's own-layer weight gradient, in closed form: W_i -= delta^T input,
  b_i -= sum_t delta, delta = r dev (-cost sign(h) silu'(z)) per token (plain SGD, no state, one
  weight-gradient-sized matmul per layer, no backward through the network). Keeps "which inputs"
  (delta is weighted by each token's input), drops the cross-layer part.
- cauchy: local, but each unit's step is the exact line-search (Gauss-Newton Cauchy) step on its
  own setpoint quadratic, times kappa: eta_i = kappa |g_i|^2 / (r sum_t a_ti^2 (x_t . g_i)^2),
  a_ti = d dev / d z = -cost sign(h) silu'(z). Scale-free: the step does not depend on cost, the
  site scale or r's size (plain local weakens as cost^2), and kappa <= 1 cannot overshoot the
  quadratic. --cost tests the scale claim (the model's cost is ~0.001, the sim's 0.5).
- adam_cap: adam, but the setpoint enters as a gradient on the layer's activations (as ScanEnergy's
  _AddGrad does) scaled so its norm is at most the norm of the gradient arriving there from everything
  else (setpoint share rho <= 1/2 per layer, activation space). Under Adam, scaling r cannot shrink a
  step where the setpoint is the only gradient; capping its share bounds whose direction a step follows.
- adam_trust: adam, then a trust region on each layer's step (as rl/step_meter.StepMeter): if the
  step moved the layer's pre-activations on this batch by more than `trust` x their spread (median
  over units of mean |dz| / std z), the layer's step is scaled back to it (z is linear in w, b here,
  so exactly). The setpoint keeps its full share; only the step size is bounded.
Components of the setpoint's backprop: how often a unit fires (the per-unit sum: bias), which
inputs it fires for (the outer product with the layer input: local adds it), and the cross-layer
signal (deeper units' errors into earlier layers: split adds it).
Measured per layer on 2048 held-out inputs (no energy, as the layer probe reads act_fn outputs):
rare (share of units open, pre-activation > 0, on < 1 % of inputs), never (open on none), width
(participation ratio of the correlation matrix), fvu of decoder 1; over the last 200 steps: rho
(median over the layer's weights of |g_sp| / (|g_sp| + |g_rest|)) and dz (median over units of
mean |z_t - z_t-1| / std z on 256 held-out inputs).
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sili_quartz.energy.energy import EnergyDynamics  # noqa: E402

UNITS, DIM, FEATS, SETPOINT, DENSITY, W_KL = 64, 32, 16, 1.0, 0.1, 0.05


def data(gen, n, dic, freq):
    on = (torch.rand(n, len(freq), generator=gen) < freq).float()
    return (on * (0.5 + torch.rand(n, len(freq), generator=gen))) @ dic


def cauchy_step(x: torch.Tensor, dev: torch.Tensor, a: torch.Tensor, r: float, kappa: float) -> torch.Tensor:
    """Per unit i, the step on its incoming weights that minimizes the Gauss-Newton model of its own
    setpoint error L_i = r/2 sum_t dev_ti^2 along the gradient, times kappa.
    x (tokens, in): the layer input; dev, a (tokens, units): the deviation and d dev / d z.
    g_i = sum_t r dev_ti a_ti x_t; g.H.g = r sum_t a_ti^2 (x_t . g_i)^2; step_i = kappa g.g / g.H.g g_i.
    r cancels, and scaling a (the cost, the site scale) scales the step by 1 / a: always the same
    fraction of the way to each unit's setpoint. Returns (units, in), to subtract."""
    g = (r * dev * a).T @ x
    ghg = r * (a.pow(2) * (x @ g.T).pow(2)).sum(0)
    return g * (kappa * g.pow(2).sum(1) / ghg.clamp_min(1e-30))[:, None]


class CappedAdd(torch.autograd.Function):
    """Identity forward; backward adds extra * min(1, cap/(1-cap) * |g| / |extra|) (share <= cap) and
    records the uncapped share |extra| / (|extra| + |g|) in rec."""

    @staticmethod
    def forward(ctx, x, extra, cap, rec):
        ctx.save_for_backward(extra)
        ctx.cap, ctx.rec = cap, rec
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        (extra,) = ctx.saved_tensors
        ne, ng = extra.norm(), g.norm()
        ctx.rec.append(float(ne / (ne + ng + 1e-30)))
        scale = torch.clamp(ctx.cap / (1 - ctx.cap) * ng / (ne + 1e-30), max=1.0)
        return g + extra * scale, None, None, None


def corr_width(h: torch.Tensor) -> float:
    h = h[:, h.std(0) > 1e-8]
    if h.shape[1] < 2:
        return float(h.shape[1])
    z = (h - h.mean(0)) / h.std(0)
    ev = torch.linalg.eigvalsh(z.T @ z / (len(z) - 1)).clamp_min(0)
    return float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(1e-30))


def run(cfg: dict) -> dict:
    lr, rt, head, mode, seed, steps, batch = (cfg[k] for k in ("lr", "rt", "head", "mode", "seed", "steps", "batch"))
    COST, kappa, trust = cfg.get("cost", 0.5), cfg.get("kappa", 0.1), cfg.get("trust", 0.07)
    torch.set_num_threads(1)  # per worker: a forked pool does not keep the parent's setting
    r = rt / batch
    g = torch.Generator().manual_seed(seed)
    dic = torch.nn.functional.normalize(torch.randn(FEATS, DIM, generator=g), dim=1)
    freq = torch.tensor([0.4, 0.3, 0.25, 0.2] + [0.08] * (FEATS - 4))
    w1 = (torch.randn(UNITS, DIM, generator=g) * DIM ** -0.5).requires_grad_()
    b1 = torch.zeros(UNITS, requires_grad=True)
    d1 = (torch.randn(UNITS, DIM, generator=g) * 0.1).requires_grad_()
    w2 = (torch.randn(UNITS, UNITS, generator=g) * UNITS ** -0.5).requires_grad_()
    b2 = torch.zeros(UNITS, requires_grad=True)
    d2 = (torch.randn(UNITS, DIM, generator=g) * 0.1).requires_grad_()
    params = [w1, b1, d1, w2, b2, d2]
    offs = [torch.zeros(UNITS), torch.zeros(UNITS)]  # bias mode: per-unit threshold offsets (not trained by AdamW)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    eds = [EnergyDynamics(drive=1e-3, activation_cost=COST, precision=W_KL, density=DENSITY, p=1.0, fire_reset_to_zero=True,
                          reactivity=0.0, setpoint=SETPOINT, wake_seed=seed + i, reactivity_limit=None,
                          rng=torch.Generator().manual_seed(seed + 10_000 + i)) for i in range(2)]
    mean_h = [None, None]
    test = data(g, 2048, dic, freq)
    probe = test[:256]
    tail = range(steps - 200, steps)
    rho = {0: [], 1: []}
    rho_act = {0: [], 1: []}  # adam_cap: uncapped activation-space share per step
    dz = {0: [], 1: []}
    z_prev = None

    def layers(x):
        z1 = x @ w1.T + b1 + offs[0]
        h1 = torch.nn.functional.silu(z1)
        z2 = h1 @ w2.T + b2 + offs[1]
        return z1, h1, z2, torch.nn.functional.silu(z2)

    for step in range(steps):
        x = data(g, batch, dic, freq)
        z = x @ w1.T + b1 + offs[0]
        h1 = torch.nn.functional.silu(z)
        outs, aux, sp, d_off = [], 0.0, 0.0, []
        h_in = h1
        for i, ed in enumerate(eds):
            if i == 1:
                z = outs[0] @ w2.T + b2 + offs[1]
                h_in = torch.nn.functional.silu(z)
            m = float(h_in.detach().abs().mean())
            mean_h[i] = m if mean_h[i] is None else 0.99 * mean_h[i] + 0.01 * m
            ed.drive = max(COST * mean_h[i], 1e-6)
            ed.decay = ed.drive / 40
            ed.exploration = min(0.001, COST * mean_h[i] / 4)
            e_before = None if ed.energy is None or ed.energy.shape != h_in.shape else ed.energy.detach().clone()
            if mode == "adam_cap" and r > 0 and e_before is not None:
                with torch.no_grad():
                    dev = e_before + ed.drive - COST * h_in.abs() - SETPOINT
                    sp = sp + float(r / 2 * dev.pow(2).sum())
                    extra = r * dev * (-COST) * torch.sign(h_in)
                h_in = CappedAdd.apply(h_in, extra, 0.5, rho_act[i] if step in tail else [])
            h_out, a, _ = ed(h_in)
            if mode == "adam_cap":
                pass
            elif r > 0 and e_before is not None:
                dev = e_before + ed.drive - COST * h_in.abs() - SETPOINT
                if mode in ("bias", "local", "cauchy"):
                    with torch.no_grad():  # d(r/2 dev^2)/dz per token, this layer's term only
                        sg = torch.sigmoid(z)
                        dsilu = sg * (1 + z * (1 - sg))
                        a_ = (-COST) * torch.sign(h_in) * dsilu  # d dev / d z
                        delta = r * dev * a_
                        inp = x if i == 0 else outs[0].detach()
                        if mode == "cauchy":
                            gi = cauchy_step(torch.cat([inp, torch.ones(len(inp), 1)], 1), dev, a_, r, kappa)
                            d_off.append((gi[:, :-1], gi[:, -1]))
                        else:
                            d_off.append(delta.sum(0) if mode == "bias" else (delta, inp))
                else:
                    sp = sp + r / 2 * dev.pow(2).sum()
            outs.append(h_out)
            aux = aux + a
        rest = ((outs[0] @ d1 - x) ** 2).mean() + head * ((outs[1] @ d2 - x) ** 2).mean() + aux
        g_rest = torch.autograd.grad(rest, params, allow_unused=True,
                                     retain_graph=torch.is_tensor(sp) and sp.requires_grad)
        g_rest = [torch.zeros_like(p) if q is None else q for p, q in zip(params, g_rest)]
        if torch.is_tensor(sp) and sp.requires_grad:
            g_sp = torch.autograd.grad(sp, params, allow_unused=True)
            g_sp = [torch.zeros_like(p) if q is None else q for p, q in zip(params, g_sp)]
        else:
            g_sp = [torch.zeros_like(p) for p in params]
        if step in tail and mode not in ("bias", "local", "cauchy", "adam_cap"):
            for li, wi in ((0, 0), (1, 3)):
                a_, b_ = g_sp[wi].abs(), g_rest[wi].abs()
                rho[li].append(float((a_ / (a_ + b_ + 1e-30)).median()))
        for p, q, s in zip(params, g_rest, g_sp):
            p.grad = q + s if mode in ("adam", "adam_trust") else q
        if mode == "adam_trust":
            old = [p.detach().clone() for p in (w1, b1, w2, b2)]
        opt.step()
        if mode == "adam_trust":
            with torch.no_grad():
                for (w, bb), (w0, b0), inp in zip(((w1, b1), (w2, b2)), ((old[0], old[1]), (old[2], old[3])),
                                                  (x, outs[0].detach())):
                    z0 = inp @ w0.T + b0
                    v = float(((inp @ w.T + bb - z0).abs().mean(0) / (z0.std(0) + 1e-8)).median())
                    if v > trust:
                        c = trust / v
                        w.copy_(w0 + c * (w - w0))
                        bb.copy_(b0 + c * (bb - b0))
        if mode == "split":
            with torch.no_grad():
                for p, s in zip(params, g_sp):
                    p -= s
        if mode == "bias":
            for o, d in zip(offs, d_off):
                o -= d
        elif mode == "cauchy":
            with torch.no_grad():
                for (w, bb), (gw, gb) in zip(((w1, b1), (w2, b2)), d_off):
                    w -= gw
                    bb -= gb
        elif mode == "local":
            with torch.no_grad():
                for (w, bb), (delta, inp) in zip(((w1, b1), (w2, b2)), d_off):
                    w -= delta.T @ inp
                    bb -= delta.sum(0)
        if step >= steps - 201:
            with torch.no_grad():
                z1p, _, z2p, _ = layers(probe)
                if z_prev is not None:
                    for li, (zn, zo) in enumerate(((z1p, z_prev[0]), (z2p, z_prev[1]))):
                        dz[li].append(float(((zn - zo).abs().mean(0) / (zn.std(0) + 1e-8)).median()))
                z_prev = (z1p, z2p)
    with torch.no_grad():
        z1, h1, z2, h2 = layers(test)
        out = {k: cfg[k] for k in ("lr", "rt", "head", "mode", "seed")} | {"cost": COST, "kappa": kappa, "trust": trust}
        fvu = float(((h1 @ d1 - test) ** 2).mean() / ((test - test.mean(0)) ** 2).mean())
        out["fvu"] = fvu if fvu == fvu else 9.99
        for li, (z, h) in enumerate(((z1, h1), (z2, h2))):
            on = (z > 0).float().mean(0)
            out[f"rare{li + 1}"] = float((on < 0.01).float().mean())
            out[f"never{li + 1}"] = float((on == 0).float().mean())
            out[f"width{li + 1}"] = corr_width(h) if torch.isfinite(h).all() else 0.0
            out[f"rho{li + 1}"] = st.median(rho[li]) if rho[li] else (st.median(rho_act[li]) if rho_act[li] else 0.0)
            out[f"dz{li + 1}"] = st.median(dz[li]) if dz[li] else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256, help="tokens per step (T); r = rt / T")
    ap.add_argument("--lrs", default="3e-4,1e-3,3e-3,1e-2,3e-2")
    ap.add_argument("--rts", default="0,0.003,0.03,0.3", help="r x T values")
    ap.add_argument("--heads", default="0,0.05,1", help="task weight on layer 2 (0 = no task gradient)")
    ap.add_argument("--modes", default="adam,split")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--costs", default="0.5", help="energy activation costs (the model's is ~0.001)")
    ap.add_argument("--kappas", default="0.1", help="cauchy mode: fraction of the line-search step")
    ap.add_argument("--trusts", default="0.07", help="adam_trust mode: largest step |dz| / std z per layer")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cfgs = []
    for lr, rt, head, mode, seed, cost, kappa, trust in itertools.product(
            [float(v) for v in a.lrs.split(",")], [float(v) for v in a.rts.split(",")], [float(v) for v in a.heads.split(",")],
            a.modes.split(","), range(a.seeds), [float(v) for v in a.costs.split(",")], [float(v) for v in a.kappas.split(",")],
            [float(v) for v in a.trusts.split(",")]):
        if mode != "adam_trust" and trust != float(a.trusts.split(",")[0]):
            continue  # trust only matters in adam_trust mode
        if rt == 0 and mode != a.modes.split(",")[0]:
            continue  # without a setpoint error the modes are the same run
        if mode != "cauchy" and kappa != float(a.kappas.split(",")[0]):
            continue  # kappa only matters in cauchy mode
        cfgs.append({"lr": lr, "rt": rt, "head": head, "mode": mode, "seed": seed, "steps": a.steps, "batch": a.batch,
                     "cost": cost, "kappa": kappa, "trust": trust})
    with Pool(a.procs) as pool:
        rows = pool.map(run, cfgs, chunksize=1)
    keys = ("fvu", "rare1", "rare2", "never1", "never2", "width1", "width2", "rho1", "rho2", "dz1", "dz2")
    groups: dict = {}
    for row in rows:
        groups.setdefault((row["lr"], row["rt"], row["head"], row["mode"], row["cost"], row["kappa"], row["trust"]), []).append(row)
    summary = []
    for (lr, rt, head, mode, cost, kappa, trust), rs in sorted(groups.items()):
        s = {"lr": lr, "rt": rt, "head": head, "mode": mode, "cost": cost, "kappa": kappa, "trust": trust, "n": len(rs)}
        for k in keys:  # a diverged seed (nan / inf) counts as 9.99 so the cell still reports
            v = [x[k] if x[k] == x[k] and abs(x[k]) < 1e6 else 9.99 for x in rs]
            s[k] = (round(st.mean(v), 4), round(st.pstdev(v), 4))
        summary.append(s)
        print(json.dumps(s), flush=True)
    json.dump({"args": vars(a), "summary": summary, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
