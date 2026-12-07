"""Simulation: do energy's KL priors make duplicate neurons die out? (the stochastic half of
bend_proofs/kl_duplicates, which settles the deterministic half)

    python tools/sims/kl_duplicates.py [--seeds 20] [--steps 3000] --out sim.json

A sparse autoencoder (24 units) learns 16 independent sparse features of mixed frequency, mixed
into 32 dimensions. More units than features, so reconstruction alone does not force duplicates
apart: what separates them is the prior (and noise). Four pairs of units start as exact duplicates
(same encoder row, same decoder column); energy-like noise on the pre-activations breaks the
symmetry. Arms: no prior, population KL (per input: the share of active units vs the density),
per-unit KL (per unit: its firing rate over the batch vs the density), both. Both priors use a
soft active count (sigmoid around a threshold), so they have a gradient.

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

import torch


def kl(r: torch.Tensor, d: float) -> torch.Tensor:
    r = r.clamp(1e-5, 1 - 1e-5)
    return r * torch.log(r / d) + (1 - r) * torch.log((1 - r) / (1 - d))


def data(gen, n, dic, freq):
    on = (torch.rand(n, len(freq), generator=gen) < freq).float()
    amp = 0.5 + torch.rand(n, len(freq), generator=gen)
    return (on * amp) @ dic


def run(arm: str, seed: int, steps: int, checkpoints: list[int], density: float = 0.1,
        w_kl: float = 0.05, noise: float = 0.05, units: int = 24, feats: int = 16, dim: int = 32) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    dic = torch.nn.functional.normalize(torch.randn(feats, dim, generator=g), dim=1)
    freq = torch.tensor([0.4, 0.3, 0.25, 0.2] + [0.08] * (feats - 4))  # a few frequent, most rare
    enc = (torch.randn(units, dim, generator=g) * 0.1).requires_grad_()
    b = torch.zeros(units, requires_grad=True)
    dec = (torch.randn(units, dim, generator=g) * 0.1).requires_grad_()
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    with torch.no_grad():
        for i, j in pairs:  # planted duplicates
            enc[j] = enc[i]
            dec[j] = dec[i]
    opt = torch.optim.Adam([enc, b, dec], lr=3e-3)
    test = data(g, 2048, dic, freq)
    out = []
    for step in range(steps + 1):
        if step in checkpoints:
            with torch.no_grad():
                h = torch.relu(test @ enc.T + b)
                hc = h - h.mean(0)
                sd = hc.norm(dim=0) + 1e-9
                c = (hc.T @ hc) / (sd[:, None] * sd[None, :])
                alive = sum(float(c[i, j]) > 0.9 for i, j in pairs) / len(pairs)
                iu = torch.triu_indices(units, units, 1)
                live = (h.std(0) > 1e-6)
                cv = c[iu[0], iu[1]][live[iu[0]] & live[iu[1]]]
                cos = torch.nn.functional.normalize(dec, dim=1) @ dic.T
                out.append({"step": step, "planted_alive": alive,
                            "dup_share": float((cv > 0.9).float().mean()) if len(cv) else 0.0,
                            "recovered": int((cos.max(0).values > 0.9).sum()),
                            "recon": float(((h @ dec - test) ** 2).mean())})
        if step == steps:
            break
        x = data(g, 256, dic, freq)
        pre = x @ enc.T + b
        pre = pre + noise * torch.randn(pre.shape, generator=g)  # energy-like noise breaks symmetry
        h = torch.relu(pre)
        loss = ((h @ dec - x) ** 2).mean()
        act = torch.sigmoid((pre - 0.1) / 0.05)  # soft active count (differentiable)
        if arm in ("population", "both"):
            loss = loss + w_kl * kl(act.mean(1), density).mean()   # per input: share of active units
        if arm in ("unit", "both"):
            loss = loss + w_kl * kl(act.mean(0), density).mean()   # per unit: firing rate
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cps = sorted(c for c in {0, 100, 300, 1000, a.steps // 2, a.steps} if c <= a.steps)
    res = {}
    for arm in ("none", "population", "unit", "both"):
        rows = [run(arm, s, a.steps, cps, w_kl=a.w_kl, noise=a.noise) for s in range(a.seeds)]
        res[arm] = {}
        for k, cp in enumerate(cps):
            pts = [r[k] for r in rows]
            res[arm][cp] = {m: (round(st.mean(p[m] for p in pts), 4), round(st.pstdev(p[m] for p in pts), 4))
                            for m in ("planted_alive", "dup_share", "recovered", "recon")}
        print(arm, json.dumps(res[arm][a.steps]), flush=True)
    json.dump({"seeds": a.seeds, "steps": a.steps, "w_kl": a.w_kl, "noise": a.noise, "checkpoints": cps, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
