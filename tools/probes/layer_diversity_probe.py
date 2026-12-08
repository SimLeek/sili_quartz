"""Diversity inside the model: how much each transformer block's output changes between frames,
and how many distinct directions a run's frames occupy at each block.

    python tools/probes/layer_diversity_probe.py --run RUN [--checkpoint auto|base|CK]
        [--frames-from RUN2] [--layers 9-16] [--pairs 120] --out div.jsonl

Pixel scenes (coverage_probe) count what the screen shows; this counts what the model makes of
it. A book with an exciting scene changes the middle layers with little pixel change; wandering
new terrain changes pixels with little abstract change. Every block is measured (a graph); the
summary is over --layers (default: the middle third), choosable at launch or through
`layer_stats` when used as a library.

Per sampled pair of consecutive frames (t, t+1), each frame read alone after the system prompt:
- change[l]: block l's output at each image patch, mean ||h(t+1) - h(t)|| / ||h(t)|| over patches
  and pairs (0 = the block ignores the frame change);
- diversity[l]: block l's patch-mean output over all sampled frames (both frames of every pair,
  each distinct frame once; 'frames' in the output; until 2026-12-07 only the first frame of
  each pair was used, so older rows are capped at --pairs); the effective number of directions
  they span, exp(entropy of the covariance's normalized eigenvalues) (1 = every frame the same
  direction; up to the number of frames); participation[l] is the order-2 version,
  tr(C)^2 / tr(C^2). No clustering radius to tune. Both depend only on the spectrum's shape, so
  spreading the same content over more neurons (duplicated units) does not raise them; only
  new content does.
- neuron_spread[l], usage_overlap[l]: the neuron side, on block l's MLP output (the hidden size;
  energy's neurons are the act_fn outputs, see neuron_eff_width), per frame the mean |h| of each neuron over the patches. neuron_spread = the fraction
  of neurons a frame effectively uses, (sum |h|)^2 / (n sum h^2); usage_overlap = mean cosine
  between frames' usage profiles. The same content spread over more neurons (H2) raises
  neuron_spread at flat diversity; scenes that recruit different neurons (H1) lower
  usage_overlap. Threshold-free: energy runs at p = 1 here, so "active" has no gate to read.
- neuron_eff_width[l], dead_share[l]: the energy neurons themselves (mlp.act_fn output, the
  intermediate neurons energy acts on; neuron_spread and the two below use the MLP output, the
  hidden size). neuron_eff_width = participation ratio of the neurons' activation covariance over
  ACT_ROWS_PER_FRAME random patches of every frame: how many independent directions the neurons
  span; duplicated and dead neurons add nothing (capped by the rows, act_rows). Divided by
  act_neurons it is the share of the layer in use. dead_share = neurons whose max |activation|
  over every sampled patch is under DEAD_FRACTION x the layer's 90th-percentile max. Compare runs at the same
  --pairs (sim analogue: docs/results/2026-12-08-capacity.md). dead_share cannot see a dead SiLU
  unit: a gate held near -1.3 outputs |silu| ~0.28 on every patch, above the threshold (and the
  dormant ratio below misses it too); kept for comparison with older rows. on_rare_share sees it.
- on_rare_share[l] = {f: share}: neurons whose act_fn output is > 0 (gate > 0, SiLU's open side)
  on under a fraction f of all patches (f = 0 gives never-on); on_freq_median[l].
- dormant_share[l] = {tau: share}: the dormant-neuron ratio of Sokar et al. 2023 (deep RL), on
  the act_fn outputs: s_i = mean|h_i| / mean_j mean|h_j| over all patches, dormant if s_i <= tau.
- act_dup_share[l], act_dup_neurons[l]: near duplicates among the energy neurons themselves,
  |correlation| > 0.9 over the sampled patches (act_rows): share of pairs, and share of neurons
  with at least one such partner. duplicate_share above is the MLP output (hidden size, 1024)
  over frame means, not the energy neurons.
- neuron_eff_width_std[l]: the participation ratio of the correlation matrix (each neuron
  standardized), so a few huge-magnitude neurons (outlier dimensions) cannot dominate it the way
  they dominate neuron_eff_width.
- neuron_redundancy[l], duplicate_share[l]: neuron against neuron (usage_overlap compares
  frames): mean |correlation| between MLP units' signed outputs across frames, and the share of
  pairs above 0.9 (near duplicates; what energy's KL priors act on, bend_proofs/kl_duplicates).
  With few frames chance correlations are high: compare runs at the same --pairs.

Separating "the data changed" from "the encoder changed" (TODO_intrinsic_rl.md): run the
- Route graph (tools/probes/circuit_graph.py, checked on planted circuits in
  tools/sims/planted_circuits.py): per patch, unit i's contribution is |down_proj input_i| x the norm
  of its down_proj column. graph_dead[l]: share of units never in any patch's nucleus (the fewest
  units carrying half the patch's contribution): inactive or feeding nothing. graph_conditional[l]:
  in a nucleus on < 1 % of patches (rare, not dead; "rarely on" counts these as closed).
  route_size[l]: units per nucleus. On GRAPH_ROWS_PER_FRAME sampled patches per frame, a unit is on
  a patch's route where it gives >= half its own peak: units_distinct[l] = connected components of
  the units' overlap graph (Jaccard >= 0.9; exact for duplicates within ~2 % weight noise, counts
  copies differing by more as distinct), routes_eff[l] and paths_eff (routes as edge sets through
  all layers) = exp(entropy) of route clusters (overlap >= 0.9). routes_eff / paths_eff did not
  separate the planted nets (both route every input differently): exploratory.
visited frames of two runs through the same encoder (--checkpoint base, --frames-from each run),
and the same frames through the base model and through the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import read_rows  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from tools.probes.circuit_graph import (  # noqa: E402
    MASS, RouteStats, contributions, nucleus, paths_eff, routes_eff, self_routes, self_units_distinct)
from sili_quartz.streaming.gamescaling import (  # noqa: E402
    MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt)


ACT_ROWS_PER_FRAME = 8  # patches per frame kept for neuron_eff_width (rows cap the width)
DEAD_FRACTION = 0.01  # a neuron is dead if its max |activation| is under this x the layer's 90th-percentile max
# (not the median: in a mostly dead layer the median max is 0 and nothing would count as dead)
ON_RARE = (0.0, 0.001, 0.01)  # on-frequency cut-offs for on_rare_share
DORMANT_TAU = (0.0, 0.025, 0.1)  # Sokar et al. 2023 use 0 and 0.025 (0.1 for a looser reading)
DUP_CORR = 0.9
GRAPH_ROWS_PER_FRAME = 16  # patches per frame kept for the route graph (unit overlaps, routes)


def parse_layers(spec: str | None, n: int) -> list[int]:
    """'9-16', '12', '4,12,20' (1-based block numbers) -> 0-based indices; None = the middle third."""
    if not spec:
        return list(range(n // 3, 2 * n // 3))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a) - 1, int(b or a)))
    return [i for i in out if 0 <= i < n]


def participation_ratio(x: np.ndarray) -> float:
    """tr(C)^2 / tr(C^2) of the rows' covariance: the order-2 effective number of directions.
    Duplicating neurons (the same content on more units) leaves it unchanged."""
    x = x - x.mean(0, keepdims=True)
    g = x @ x.T  # same non-zero spectrum as the covariance
    return float(np.trace(g) ** 2 / max(float((g * g).sum()), 1e-30))


def effective_directions(x: np.ndarray) -> float:
    """exp(entropy) of the normalized eigenvalues of the rows' covariance (rows = frames)."""
    x = x - x.mean(0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False) ** 2
    p = s / max(s.sum(), 1e-30)
    p = p[p > 0]
    return float(math.exp(-(p * np.log(p)).sum()))


def neuron_spread(u: np.ndarray) -> float:
    """(sum |h|)^2 / (n sum h^2) of one frame's neuron magnitudes: the fraction of neurons
    effectively used (1 = all equally, 1/n = one). Threshold-free."""
    a = np.abs(u)
    return float(a.sum() ** 2 / max(len(a) * float((a * a).sum()), 1e-30))


def usage_overlap(us: np.ndarray) -> float:
    """Mean cosine between frames' |h| profiles (rows = frames): 1 = every scene uses the same
    neurons in the same proportions; lower = different scenes recruit different neurons."""
    a = np.abs(us)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    g = a @ a.T
    n = len(a)
    return float((g.sum() - np.trace(g)) / max(n * (n - 1), 1))


def neuron_redundancy(sig: np.ndarray, hi: float = 0.9) -> tuple[float, float]:
    """Rows = frames, columns = neurons (signed mean output). Mean |correlation| between neuron
    pairs across frames, and the share of pairs above `hi` (near-duplicate neurons)."""
    x = sig[:, sig.std(0) > 1e-8]
    if x.shape[1] < 2 or x.shape[0] < 3:
        return float("nan"), float("nan")
    c = np.abs(np.corrcoef(x.T))
    iu = np.triu_indices(c.shape[0], 1)
    v = c[iu]
    return float(v.mean()), float((v > hi).mean())


@torch.no_grad()
def block_outputs(model, proc, system: str, frame: Image.Image, mlp_out: list | None = None,
                  act_out: list | None = None, down_in: list | None = None) -> list[torch.Tensor]:
    """Each block's output (n_layers tensors of (patches, d)) at the frame's image tokens; with
    mlp_out (a list), also each block's MLP output there (hidden size), appended to it; with act_out,
    each block's MLP activation (mlp.act_fn output, the intermediate neurons energy acts on); with
    down_in, the input to each block's down_proj (act_fn(gate) * up: what each unit writes, before
    its output weights)."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": USER_TEXT}, {"type": "image", "image": frame}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                   add_generation_prompt=True).to(model.device)
    ids = inp["input_ids"][0].tolist()
    img = model.config.image_token_id
    a = ids.index(img)
    b = a
    while b < len(ids) and ids[b] == img:
        b += 1
    hooks, caught, acts, downs = [], [], [], []
    if mlp_out is not None:
        for layer in model.model.language_model.layers:
            hooks.append(layer.mlp.register_forward_hook(lambda _m, _i, o: caught.append(o)))
    if act_out is not None:
        for layer in model.model.language_model.layers:
            hooks.append(layer.mlp.act_fn.register_forward_hook(lambda _m, _i, o: acts.append(o)))
    if down_in is not None:
        for layer in model.model.language_model.layers:
            hooks.append(layer.mlp.down_proj.register_forward_hook(lambda _m, i, _o: downs.append(i[0])))
    try:
        hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
    finally:
        for h in hooks:
            h.remove()
    if mlp_out is not None:
        mlp_out.extend(o[0, a:b].float() for o in caught)
    if act_out is not None:  # act_fn sees (batch, tokens, ff) or flat tokens
        act_out.extend((o[0] if o.dim() == 3 else o)[a:b].float() for o in acts)
    if down_in is not None:
        down_in.extend((o[0] if o.dim() == 3 else o)[a:b].float() for o in downs)
    return [h[0, a:b].float() for h in hs[1:]]


@torch.no_grad()  # nothing here trains; a weight norm with grad would keep every frame's graph alive
def layer_stats(model, proc, system: str, pairs: list[tuple[Image.Image, Image.Image]]) -> dict:
    """change[l] over (frame t, frame t+1) pairs; diversity and the neuron statistics over every
    distinct frame in the pairs (both sides; a frame shared by two pairs, i.e. the same Image
    object, counts once: a duplicated row would up-weight its direction in the spectrum)."""
    change, pooled, usage, signed, seen = None, [], [], [], set()
    rows: list[list[torch.Tensor]] = []  # per layer: a few patches' MLP activations per frame
    peak: list[torch.Tensor] | None = None  # per layer: each neuron's max |activation| over all patches
    on_count: list[torch.Tensor] | None = None  # per layer: patches where the neuron's output is > 0
    abs_sum: list[torch.Tensor] | None = None  # per layer: sum of |activation| over all patches
    n_patches = 0
    gen = torch.Generator().manual_seed(0)
    layers = model.model.language_model.layers if model is not None else []  # tests pass a fake: no graph
    w_norm = [layer.mlp.down_proj.weight.float().norm(dim=0) for layer in layers]  # each unit's output-weight norm
    routes = [RouteStats(unit_gram=False) for _ in layers]  # nucleus counts over every patch
    c_rows: list[list[torch.Tensor]] = [[] for _ in layers]  # sampled patches' contributions

    def keep(frame, h, m, acts, downs) -> None:
        nonlocal peak, on_count, abs_sum, n_patches
        if id(frame) in seen:
            return
        seen.add(id(frame))
        if acts:
            idx = torch.randperm(acts[0].shape[0], generator=gen)[:ACT_ROWS_PER_FRAME]
            if not rows:
                rows.extend([] for _ in acts)
            for l, x in enumerate(acts):
                rows[l].append(x[idx.to(x.device)].half().cpu())
            mx = [x.abs().amax(0).cpu() for x in acts]
            peak = mx if peak is None else [torch.maximum(p, q) for p, q in zip(peak, mx)]
            on = [(x > 0).sum(0).double().cpu() for x in acts]
            ab = [x.abs().sum(0).double().cpu() for x in acts]
            on_count = on if on_count is None else [p + q for p, q in zip(on_count, on)]
            abs_sum = ab if abs_sum is None else [p + q for p, q in zip(abs_sum, ab)]
            n_patches += acts[0].shape[0]
        if downs:
            gi = torch.randperm(downs[0].shape[0], generator=gen)[:GRAPH_ROWS_PER_FRAME]
            for l, x in enumerate(downs):
                c = x.abs() * w_norm[l]  # circuit_graph.contributions, with the norms computed once
                routes[l].add(nucleus(c))
                c_rows[l].append(c[gi.to(c.device)].half().cpu())
        usage.append(np.stack([x.abs().mean(0).cpu().numpy() for x in m]))  # (layers, d): mean |h| per neuron
        signed.append(np.stack([x.mean(0).cpu().numpy() for x in m]))
        pooled.append(np.stack([x.mean(0).cpu().numpy() for x in h]))

    for f0, f1 in pairs:
        m0: list = []
        m1: list = []
        a0: list = []
        a1: list = []
        d0: list = []
        d1: list = []
        g0, g1 = ({"down_in": d0}, {"down_in": d1}) if layers else ({}, {})
        h0, h1 = block_outputs(model, proc, system, f0, m0, a0, **g0), block_outputs(model, proc, system, f1, m1, a1, **g1)
        keep(f0, h0, m0, a0, d0)
        keep(f1, h1, m1, a1, d1)
        c = [float(((y - x).norm(dim=1) / (x.norm(dim=1) + 1e-6)).mean()) for x, y in zip(h0, h1)]
        change = c if change is None else [u + v for u, v in zip(change, c)]
    n = len(pairs)
    pooled = np.stack(pooled)  # (frames, layers, d)
    usage = np.stack(usage)  # (frames, layers, d)
    signed = np.stack(signed)  # (frames, layers, d)
    red = [neuron_redundancy(signed[:, l]) for l in range(signed.shape[1])]
    width, dead, width_std, rare, freq_med, dormant, dup, dup_n = [], [], [], [], [], [], [], []
    for l in range(len(rows)):
        x = torch.cat(rows[l]).float()
        width.append(round(participation_ratio(x.numpy()), 2))
        p = peak[l]
        dead.append(round(float((p < DEAD_FRACTION * torch.quantile(p.float(), 0.9)).float().mean()), 5))
        freq = on_count[l] / max(n_patches, 1)
        rare.append({str(f): round(float(((freq <= f) if f == 0 else (freq < f)).double().mean()), 5) for f in ON_RARE})
        freq_med.append(round(float(freq.median()), 4))
        s = abs_sum[l] / max(n_patches, 1)
        s = s / max(float(s.mean()), 1e-30)
        dormant.append({str(t): round(float((s <= t).double().mean()), 5) for t in DORMANT_TAU})
        sd = x.std(0)
        z = (x[:, sd > 1e-8] - x[:, sd > 1e-8].mean(0)) / sd[sd > 1e-8]
        width_std.append(round(participation_ratio(z.numpy()), 2))
        c = (z.T @ z / max(len(z) - 1, 1)).abs()
        c.fill_diagonal_(0)
        hi = c > DUP_CORR
        k = c.shape[0]
        dup.append(round(float(hi.sum()) / 2 / max(k * (k - 1) / 2, 1), 7))
        dup_n.append(round(float(hi.any(1).sum()) / max(x.shape[1], 1), 5))
    graph = {"graph_dead": [], "graph_conditional": [], "route_size": [], "units_distinct": [], "routes_eff": []}
    qs = []
    for l, rs in enumerate(routes):
        if rs.count is None:
            break
        u = rs.unit_summary()
        for k in ("graph_dead", "graph_conditional", "route_size"):
            graph[k].append(round(u[k], 5))
        q = self_routes(torch.cat(c_rows[l]).float().to(w_norm[l].device), rs.count.to(w_norm[l].device) > 0).float()
        qs.append(q)
        graph["units_distinct"].append(self_units_distinct(q))
        graph["routes_eff"].append(round(routes_eff(q), 1))
    graph["paths_eff"] = round(paths_eff(qs), 1) if len(qs) > 1 else None
    graph["graph_rows"] = int(qs[0].shape[0]) if qs else 0
    graph["graph_mass"] = MASS
    return {"frames": len(pooled), "change": [round(v / n, 4) for v in change], **graph,
            "act_neurons": int(peak[0].numel()) if peak else None, "act_rows": int(sum(len(r) for r in rows[0])) if rows else 0,
            "neuron_eff_width": width, "dead_share": dead, "act_patches": n_patches,
            "on_rare_share": rare, "on_freq_median": freq_med, "dormant_share": dormant,
            "act_dup_share": dup, "act_dup_neurons": dup_n, "neuron_eff_width_std": width_std,
            "diversity": [round(effective_directions(pooled[:, l]), 2) for l in range(pooled.shape[1])],
            "participation": [round(participation_ratio(pooled[:, l]), 2) for l in range(pooled.shape[1])],
            "neuron_spread": [round(float(np.mean([neuron_spread(u) for u in usage[:, l]])), 4)
                              for l in range(usage.shape[1])],
            "usage_overlap": [round(usage_overlap(usage[:, l]), 4) for l in range(usage.shape[1])],
            "neuron_redundancy": [round(r[0], 4) for r in red],
            "duplicate_share": [round(r[1], 5) for r in red]}


def sample_pairs(run: Path, n: int) -> list[tuple[Path, Path]]:
    rows = read_rows(run / "actor.jsonl", run / "replay")
    frames = {r["n"]: run / "replay" / f"{r['n']:06d}.jpg" for r in rows}
    ok = [k for k in sorted(frames) if k + 1 in frames and frames[k].exists() and frames[k + 1].exists()]
    if not ok:
        return []
    idx = np.linspace(0, len(ok) - 1, min(n, len(ok))).round().astype(int)
    return [(frames[ok[i]], frames[ok[i] + 1]) for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the run whose checkpoint is measured")
    ap.add_argument("--checkpoint", default="auto", help="auto = the run's last checkpoint (base if none), base, or a path")
    ap.add_argument("--frames-from", type=Path, default=None, help="take the frames from this run (default --run)")
    ap.add_argument("--layers", default=None, help="blocks in the summary, 1-based: '9-16', '12', '4,12,20' (default: middle third)")
    ap.add_argument("--pairs", type=int, default=120, help="frame pairs, evenly spaced through the run")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ck = a.checkpoint
    if ck == "auto":
        cks = sorted((a.run / "checkpoints").glob("step_*.pt"))
        ck = str(cks[-1]) if cks else "base"
    src = a.frames_from or a.run
    pairs = sample_pairs(src, a.pairs)
    if not pairs:
        raise SystemExit(f"no consecutive frames in {src}")

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    if ck != "base":
        load_checkpoint(model, ck)
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    opened: dict[Path, Image.Image] = {}  # one Image per path, so layer_stats counts a shared frame once
    for p in {p for pr in pairs for p in pr}:
        opened[p] = Image.open(p).convert("RGB")
    imgs = [(opened[x], opened[y]) for x, y in pairs]
    st = layer_stats(model, proc, system, imgs)
    sel = parse_layers(a.layers, len(st["change"]))
    row = {"run": a.run.name, "checkpoint": ck if ck == "base" else Path(ck).name, "frames_from": src.name,
           "pairs": len(pairs), "summary_layers": [i + 1 for i in sel],
           "change_summary": round(float(np.mean([st["change"][i] for i in sel])), 4),
           "diversity_summary": round(float(np.mean([st["diversity"][i] for i in sel])), 2), **st}
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
