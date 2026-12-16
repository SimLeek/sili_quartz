"""Per-site energy calibration from the base model (GPU): a drive multiplier and decay divisor per site.

    python tools/energy_calibrate.py --ref RUN --out energy_calibration.json [--windows 40] [--io-cost-mult 2]

Why (2026-12-11): with one dose for every site, energy's calm band is +-2 / decay_div = +-5% of the site
mean while a site's neurons spread ~+-40%, so 1-40% of neurons sat in it (4-14% at the inputs, 1% at the
last layer): tools/probes/energy_calibration_probe.py. Per site, from each neuron's mean |activity| over
gameplay windows of RUN (frames and actions replayed, all tokens: what energy's scan sees), as a ratio r
to the site mean: actor_objective.calibrate_site centres the median neuron on the setpoint and sizes the
band to hold the 10th-90th percentile neurons. The file also holds the site means it was measured
against; the trainer uses them with --energy-calibration, so the ratios stay valid.

--io-cost-mult raises energy on the input sites (token embeddings, vision merger): a chosen value (user,
2026-12-11: the input side is dense, the hardest to predict, and what the agent's actions change most),
not derived. Per site the file reports the predicted share of neurons inside the band before and after.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from behavior_stats import frame_class  # noqa: E402
from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.actor_objective import (  # noqa: E402
    DECAY_DIV, E_EXHAUST, calibrate_site, io_modules, measure_io_means, measure_site_means, site_modules,
)
from sili_quartz.energy.energy_scan import KL_THRESHOLD  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def on_runs(on: torch.Tensor) -> torch.Tensor:
    """Lengths of every run of consecutive active tokens, per neuron, of a (tokens, neurons) bool map."""
    pad = torch.zeros(1, on.shape[1], dtype=torch.int8, device=on.device)
    d = torch.diff(torch.cat([pad, on.to(torch.int8), pad]), dim=0)
    st = (d.T == 1).nonzero()  # (neuron, t), ordered by neuron then t
    en = (d.T == -1).nonzero()
    return (en[:, 1] - st[:, 1]).cpu()


def hill(x: torch.Tensor, frac: float) -> float:
    """Hill estimate of the tail index alpha over the top frac of x (> 0): P(X > x) ~ x^-alpha."""
    x = torch.sort(x[x > 0].double(), descending=True).values
    k = max(2, int(len(x) * frac))
    if len(x) <= k:
        return float("nan")
    return float(1.0 / torch.log(x[:k] / x[k]).mean())


def shape_stats(x: torch.Tensor) -> dict:
    """Is x lognormal (log x symmetric: skew ~ 0) or power-law tailed (Hill alpha)? x >= 0."""
    pos = x[x > 0].double()
    lx = pos.log()
    sd = float(lx.std())
    skew = float(((lx - lx.mean()) ** 3).mean() / lx.std() ** 3) if sd > 0 else float("nan")
    return {"zero_share": round(float((x <= 0).double().mean()), 5), "log_mean": round(float(lx.mean()), 4),
            "log_sd": round(sd, 4), "log_skew": round(skew, 4), "decades_1_99": round(float(
                (torch.quantile(pos.float(), 0.99) / torch.quantile(pos.float(), 0.01)).log10()), 3),
            "hill_top5": round(hill(x, 0.05), 3), "hill_top1": round(hill(x, 0.01), 3)}


def in_band(r: torch.Tensor, m: float, div: float) -> float:
    """Share of neurons whose settled energy div (1 - r / m) lies inside the +-2 limits."""
    e = div * (1 - r / m)
    return float(((e > -2) & (e < 2)).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True, help="a run whose gameplay frames and actions are replayed")
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--io-cost-mult", type=float, default=2.0)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rates-out", type=Path, default=None,
                    help="also save each site's per-neuron mean activity over the site mean (a list of tensors, "
                         "make_energy's order) for per-neuron setpoints (actor_objective.apply_rates)")
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    rows = read_rows(a.ref / "actor.jsonl", a.ref / "replay")
    W = a.window
    ok = [i for i in range(len(rows) - W) if rows[i + W - 1]["n"] - rows[i]["n"] == W - 1]
    random.Random(a.seed).shuffle(ok)
    starts = []
    for i in ok:  # gameplay windows: what a healthy state is calibrated on
        if frame_class(a.ref / "replay" / f"{rows[i + W - 1]['n']:06d}.jpg") == "play":
            starts.append(i)
        if len(starts) >= a.windows:
            break
    assert starts, f"no gameplay frames in {a.ref}"

    def render(win):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for r in win:
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    first = render(rows[starts[0]:starts[0] + W])
    with torch.no_grad():  # the site means, measured as the actor measures them
        mlp_means, attn_means = measure_site_means(model, lambda: model(**first, logits_to_keep=1))
        io_means = measure_io_means(model, lambda: model(**first, logits_to_keep=1))
    mlp, attn = site_modules(model)
    mods = list(mlp) + list(attn) + list(io_modules(model))  # make_energy's site order
    L = len(mlp)
    names = [f"mlp{l}" for l in range(L)] + [f"attn{l}" for l in range(L)] + ["embed", "merger"]
    site_mean = list(mlp_means) + list(attn_means) + list(io_means)
    sums: list[torch.Tensor | None] = [None] * len(mods)
    counts = [0] * len(mods)
    act_sums: list[torch.Tensor | None] = [None] * len(mods)
    sq_sums: list[torch.Tensor | None] = [None] * len(mods)
    runs_: list[list[torch.Tensor]] = [[] for _ in mods]
    sites_flat = [m is io_modules(model)[1] for m in mods]  # the merger's rows are image tokens of several frames
    act_cnts: list[torch.Tensor | None] = [None] * len(mods)
    captured: dict[int, torch.Tensor] = {}

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[i] = h.detach().float().reshape(-1, h.shape[-1]).abs()
        return f

    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mods)]
    with torch.no_grad():
        for s0 in starts:
            captured.clear()
            model(**render(rows[s0:s0 + W]), logits_to_keep=1)
            for i, h in captured.items():
                sums[i] = h.sum(0) if sums[i] is None else sums[i] + h.sum(0)
                counts[i] += h.shape[0]
                on = h > KL_THRESHOLD * site_mean[i]  # active as energy's KL soft count calls it
                a_sum = (h * on).sum(0)
                a_cnt = on.sum(0).float()
                act_sums[i] = a_sum if act_sums[i] is None else act_sums[i] + a_sum
                act_cnts[i] = a_cnt if act_cnts[i] is None else act_cnts[i] + a_cnt
                sq = (h * h).sum(0)
                sq_sums[i] = sq if sq_sums[i] is None else sq_sums[i] + sq
                if not (sites_flat[i]):  # activation periods: lengths of consecutive active tokens
                    runs_[i].append(on_runs(on))
    for h in handles:
        h.remove()

    sites, rates, mags, dists = [], [], [], []
    for i, nm in enumerate(names):
        r = (sums[i] / counts[i]) / site_mean[i]  # each neuron's mean |activity| over the site mean
        rates.append(r.cpu())
        # mean |activity| while active, over the site mean (0 for a neuron never active)
        mags.append((act_sums[i] / act_cnts[i].clamp(min=1) / site_mean[i]).cpu())
        mean_ = sums[i] / counts[i]
        cv = ((sq_sums[i] / counts[i] - mean_ ** 2).clamp(min=0).sqrt() / mean_.clamp(min=1e-12)).cpu()
        dist = {"rate": shape_stats(r.cpu()), "duty": shape_stats((act_cnts[i] / counts[i]).cpu()),
                "cv_over_tokens_median": round(float(cv.median()), 4)}  # exponential activity: cv 1
        if runs_[i]:
            L = torch.cat(runs_[i]).double()
            dist["on_runs"] = {"n": int(L.numel()), "mean": round(float(L.mean()), 3),
                               "q50_90_99_999": [float(torch.quantile(L.float(), q)) for q in (0.5, 0.9, 0.99, 0.999)],
                               "hill_top5": round(hill(L, 0.05), 3), "hill_top1": round(hill(L, 0.01), 3)}
        dists.append({"name": names[i], **dist})
        r10, r50, r90 = (float(torch.quantile(r, q)) for q in (0.1, 0.5, 0.9))
        m, div = calibrate_site(r10, r50, r90)
        sites.append({"name": nm, "r10": round(r10, 4), "r50": round(r50, 4), "r90": round(r90, 4),
                      "drive_mult": round(m, 5), "decay_div": round(div, 4),
                      "cost_mult": a.io_cost_mult if nm in ("embed", "merger") else 1.0,
                      "in_band_before": round(in_band(r, 1.0, DECAY_DIV), 4),
                      "in_band_after": round(in_band(r, m, div), 4)})
    out = {"ref": str(a.ref), "windows": len(starts), "model": a.model, "distributions": dists,
           "means": {"mlp": mlp_means, "attn": attn_means, "io": io_means}, "sites": sites}
    a.out.write_text(json.dumps(out, indent=1))
    if a.rates_out is not None:
        torch.save({"rate": rates, "active_mag": mags}, a.rates_out)
        for nm, r, m, s_ in zip(names, rates, mags, sites):
            q = [float(torch.quantile(r, v)) for v in (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999)]
            duty = (r / m.clamp(min=1e-9)).clamp(max=1)
            dq = [float(torch.quantile(duty, v)) for v in (0.5, 0.9, 0.99, 0.999)]
            div = s_["decay_div"]
            c_ = (div - 1) / (div - E_EXHAUST)
            print(f"{nm:>7} rate .1/1/10/50/90/99/99.9%: " + " ".join(f"{v:.3g}" for v in q)
                  + "  duty 50/90/99/99.9%: " + " ".join(f"{v:.2f}" for v in dq)
                  + f"  capped at duty {c_:.2f}: {float((duty > c_).float().mean()):.3%}")
    for d_ in dists:
        print(json.dumps(d_))
    for s in sites:
        print(f"{s['name']:>7}: r {s['r10']:.2f}/{s['r50']:.2f}/{s['r90']:.2f}  drive x{s['drive_mult']:.3f}  "
              f"decay_div {s['decay_div']:.2f}  in band {s['in_band_before']:.0%} -> {s['in_band_after']:.0%}")


if __name__ == "__main__":
    main()
