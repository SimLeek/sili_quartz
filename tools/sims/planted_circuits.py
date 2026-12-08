"""Planted circuits: do the width and on-frequency metrics, and the route-graph measures, see what a
hand-built network actually does?

    python tools/sims/planted_circuits.py [--tokens 20000] [--seed 0]

Inputs: 8 binary features (each on with p = 0.3, value 1 + small noise). Layer 1 (SiLU, gain 4 so a
unit is either clearly on or near 0, as a trained unit) has units of known roles:
  feature   8   fires with one feature                         (on ~30 %)
  dup       4   exact copies of feature units 0-3               (on ~30 %)
  and2      6   fires only when 2 given features are both on    (on ~9 %)
  and3      4   3 features                                      (on ~2.7 %)
  and4      4   4 features                                      (on ~0.8 %: "rarely on")
  xor       4   a and not b (two pairs, both directions)        (on ~21 %)
  gated     2   a and c and not b                               (on ~6 %)
  dead      6   bias -6: never on (outputs ~ -0.015 everywhere)
  noise     6   random input weights, on often, output weight 0 (feeds nothing)
Each live unit writes its own output direction (duplicates write their original's), dead units a
random direction (connected, never active), noise units nothing. Layer 2: 8 units, each an AND of two
layer-1 units (random distinct pairs of live units), so paths through depth are combinations.
The "combos off" control replaces every and/xor/gated unit by a copy of a feature unit (same width,
no combinations). Ground truth: dead and noise are the only units that do nothing; duplicates are
redundant; everything else is a distinct unit.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.probes.circuit_graph import (  # noqa: E402
    RouteStats, contributions, nucleus, paths_eff, routes_eff, self_routes, self_units_distinct)

FEATS, GAIN, P_ON = 8, 4.0, 0.3
LAYER2 = 8  # layer-2 AND units (a path-diversity readout only; the checked measures are layer 1's)


def build(combos: bool, seed: int, jitter: float = 0.0):
    g = torch.Generator().manual_seed(seed)
    rows, bias, kinds, outs = [], [], [], []
    out_dim = 64
    nxt = [0]

    def unit(kind, w, b, out="own"):
        rows.append(torch.tensor(w, dtype=torch.float32) * GAIN)
        bias.append(b * GAIN)
        kinds.append(kind)
        if out == "own":
            v = torch.zeros(out_dim)
            v[nxt[0] % out_dim] = 1.0
            nxt[0] += 1
        elif out == "none":
            v = torch.zeros(out_dim)
        elif out == "random":
            v = torch.nn.functional.normalize(torch.randn(out_dim, generator=g), dim=0)
        else:
            v = out
        outs.append(v)
        return v

    def onehot(*idx, neg=()):
        w = [0.0] * FEATS
        for i in idx:
            w[i] = 1.0
        for i in neg:
            w[i] = -1.0
        return w

    feat_out = [unit("feature", onehot(k), -0.5) for k in range(FEATS)]
    for k in range(4):
        unit("dup", onehot(k), -0.5, out=feat_out[k])
    combo = []
    combo += [("and2", onehot(a, b), -1.5) for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 4), (1, 5))]
    combo += [("and3", onehot(a, b, c), -2.5) for a, b, c in ((0, 1, 2), (3, 4, 5), (5, 6, 7), (0, 3, 6))]
    combo += [("and4", onehot(a, b, c, d), -3.5) for a, b, c, d in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 2, 4, 6), (1, 3, 5, 7))]
    combo += [("xor", onehot(a, neg=(b,)), -0.5) for a, b in ((0, 1), (1, 0), (2, 3), (3, 2))]
    combo += [("gated", onehot(a, c, neg=(b,)), -1.5) for a, b, c in ((0, 1, 2), (4, 5, 6))]
    for i, (kind, w, b) in enumerate(combo):
        if combos:
            unit(kind, w, b)
        else:
            k = i % FEATS
            unit("feature_copy", onehot(k), -0.5)  # same width, no combination, its own output
    for _ in range(6):
        unit("dead", [0.0] * FEATS, -6.0, out="random")
    for _ in range(6):
        unit("noise", (torch.randn(FEATS, generator=g) * 0.5).tolist(), 0.0, out="none")
    w1, b1, w_out = torch.stack(rows), torch.tensor(bias), torch.stack(outs, 1)
    truth_w = w1.clone()
    if jitter:  # near-duplicates instead of exact ones, as in a trained model
        w1 = w1 + jitter * GAIN * torch.randn(w1.shape, generator=g)
        b1 = b1 + jitter * GAIN * torch.randn(b1.shape, generator=g)
    # layer 2: ANDs of LAYER2 distinct pairs of live layer-1 units, drawn at random (seeded), so the
    # combo net and its control get pairs the same way
    n1 = len(kinds)
    live = [i for i, k in enumerate(kinds) if k not in ("dead", "noise")]
    all_pairs = [(a, b) for ai, a in enumerate(live) for b in live[ai + 1:]]
    pairs = [all_pairs[int(i)] for i in torch.randperm(len(all_pairs), generator=g)[:LAYER2]]
    w2 = torch.zeros(LAYER2, n1)
    for j, (a, b) in enumerate(pairs):
        w2[j, a] = w2[j, b] = GAIN
    b2 = torch.full((LAYER2,), -0.6 * GAIN)  # one input on (~0.44 each after / GAIN): off; both: on
    w_out2 = torch.eye(LAYER2)
    return w1, b1, w_out, kinds, w2, b2, w_out2, truth_w


def data(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + 1)
    on = (torch.rand(n, FEATS, generator=g) < P_ON).float()
    return on * (1 + 0.05 * torch.randn(n, FEATS, generator=g))


def corr_width(h: torch.Tensor) -> float:
    h = h[:, h.std(0) > 1e-8]
    z = (h - h.mean(0)) / h.std(0)
    ev = torch.linalg.eigvalsh(z.T @ z / (len(z) - 1)).clamp_min(0)
    return float(ev.sum() ** 2 / ev.pow(2).sum())


def measure(combos: bool, n: int, seed: int, jitter: float = 0.0) -> dict:
    w1, b1, w_out, kinds, w2, b2, w_out2, truth_w = build(combos, seed, jitter)
    x = data(n, seed)
    z1 = x @ w1.T + b1
    h1 = torch.nn.functional.silu(z1)
    h2 = torch.nn.functional.silu(torch.nn.functional.silu(z1).clamp_min(0) / GAIN @ w2.T + b2)
    c1, c2 = contributions(h1, w_out), contributions(h2, w_out2)
    r1, r2 = nucleus(c1), nucleus(c2)
    st = RouteStats()
    sample = torch.arange(0, n, max(n // 2000, 1))[:2000]
    st.add(r1, sample)
    st2 = RouteStats()
    st2.add(r2, sample)
    on = (z1 > 0).float().mean(0)
    cnt = r1.float().sum(0)
    by = {}
    for k in dict.fromkeys(kinds):
        m = torch.tensor([kk == k for kk in kinds])
        by[k] = {"n": int(m.sum()), "on_freq": round(float(on[m].mean()), 4),
                 "rarely_on": round(float((on[m] < 0.01).float().mean()), 3),
                 "graph_dead": round(float((cnt[m] == 0).float().mean()), 3),
                 "route_freq": round(float((cnt[m] / n).mean()), 4)}
    alive_truth = torch.tensor([k not in ("dead", "noise") for k in kinds])
    graph_alive = cnt > 0
    s1 = routes_eff(st.sample_routes())
    # per-unit (self-threshold) routes on the sample, alive units only
    alive1, alive2 = cnt > 0, r2.float().sum(0) > 0
    q1, q2 = self_routes(c1[sample], alive1).float(), self_routes(c2[sample], alive2).float()
    self_units = self_units_distinct(q1)
    return {"combos": combos, "jitter": jitter, "units": len(kinds), "by_kind": by,
            "corr_width": round(corr_width(h1), 2),
            "corr_width_without_noise": round(corr_width(h1[:, torch.tensor([k != "noise" for k in kinds])]), 2),
            "true_distinct": len({tuple(truth_w[i].tolist()) for i, k in enumerate(kinds) if k not in ("dead", "noise")}),
            "rarely_on_share": round(float((on < 0.01).float().mean()), 3),
            "graph": {k: round(v, 3) for k, v in st.unit_summary().items()},
            "graph_alive_matches_truth": bool(torch.equal(graph_alive, alive_truth)),
            "routes_eff_l1": round(s1, 1), "routes_eff_l2": round(routes_eff(st2.sample_routes()), 1),
            "paths_eff": round(paths_eff([st.sample_routes(), st2.sample_routes()]), 1),
            "self_units_distinct": self_units, "self_routes_l1": round(routes_eff(q1), 1),
            "self_routes_l2": round(routes_eff(q2), 1), "self_paths": round(paths_eff([q1, q2]), 1),
            "distinct_inputs": int(torch.unique((x > 0.5).int(), dim=0).shape[0])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitters", default="0,0.02,0.05,0.1", help="relative weight noise (near-duplicates)")
    a = ap.parse_args()
    for jit in (float(v) for v in a.jitters.split(",")):
        for combos in (True, False):
            print(json.dumps(measure(combos, a.tokens, a.seed, jit)))


if __name__ == "__main__":
    main()
