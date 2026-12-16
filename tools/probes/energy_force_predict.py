"""Predict, per dose, how much energy would force neurons above or below their activity (GPU).

    python tools/probes/energy_force_predict.py --ref RUN --calibration CAL.json --out OUT.jsonl \
        --start N --decisions 240 [--doses 0.1 0.33 1 3 10 33]

Question (user, 2026-12-16): energy forces activity; whether it forces neurons above or below their
ideal activity should be predictable from the activity itself, per dose, without playing a run.

Energy is a leaky integrator per neuron: e_t = (1 - decay) e_{t-1} + drive + expl * noise_t - cost * |x_t|,
forced to fire (activity forced UP: a neuron quieter than its site's setpoint for long enough) at e >= 2
and shut off (forced DOWN: busier) at e <= -2. Every term of the dose scales drive, cost and decay
alike, so a neuron's fixed point does not depend on the dose; the dose sets the integration time
(1 / decay tokens) and, with it, how much of the activity's own fluctuation reaches the thresholds.

RUN's consecutive decisions are replayed with energy off (W-turn windows; each decision's new tokens:
its frame and its action), the stream every site's neurons see in order, and the integrator is run on
it for each dose, linearly (no reset after a forced event: the share of entries whose energy is past a
threshold, an upper bound on the share forced). Three starting points:
  rest         e = 0 at the stretch's start (a fresh actor; the learner's windows start here too)
  equilibrium  e = the neuron's fixed point over the stretch (a long-running actor at that dose)
  trained      each neuron's mean activity moved onto the setpoint, e = 1 (the limit training aims
               for: the setpoint gradient and fan-out remove each neuron's offset, its fluctuation stays)
Per dose, start, site group and frame class (tools/behavior_stats.frame_class): the shares forced up
and forced down.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from behavior_stats import frame_class  # noqa: E402
from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.energy.energy_scan import ACTIVATION_THRESHOLD  # noqa: E402
from sili_quartz.rl.actor_objective import (  # noqa: E402
    apply_calibration, image_runs, io_modules, make_energy, turn_positions,
)
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402

STARTS = ("rest", "equilibrium", "trained")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--start", type=int, required=True, help="first decision n of the stretch")
    ap.add_argument("--decisions", type=int, default=240)
    ap.add_argument("--doses", type=float, nargs="+", default=[0.1, 0.33, 1, 3, 10, 33])
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    rows = read_rows(a.ref / "actor.jsonl", a.ref / "replay")
    by_n = {r["n"]: i for i, r in enumerate(rows)}
    W = a.window
    idx = [by_n[n] for n in range(a.start, a.start + a.decisions) if n in by_n and n - W + 1 in by_n]
    assert all(rows[i]["n"] - rows[i - W + 1]["n"] == W - 1 for i in idx), "the stretch has gaps"

    def render(win):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for r in win:
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    cal = json.loads(a.calibration.read_text())
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    image_token = model.config.image_token_id
    energy = make_energy(model, cal["means"]["mlp"], cal["means"]["attn"], io_means=cal["means"]["io"])
    apply_calibration(energy, cal)
    for h in energy.handles:  # the sites and their doses only: the forwards run without energy
        h.remove()
    sites = energy.sites
    names = [s["name"] for s in cal["sites"]]
    group = ["mlp" if n.startswith("mlp") else "attn" if n.startswith("attn") else n for n in names]
    merger = len(sites) - 1
    cur: dict[int, torch.Tensor] = {}

    def grab(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cur[i] = h.detach().float().reshape(-1, h.shape[-1])
        return f

    handles = [s.module.register_forward_hook(grab(i)) for i, s in enumerate(sites)]

    def stream():
        """Per decision: its frame class and, per site, the activity |x| (alive entries) of its new tokens."""
        for i in idx:
            inp = render(rows[i - W + 1:i + 1])
            ids = inp["input_ids"][0].tolist()
            turns = turn_positions(ids, tok, prefill="<|action_start|")
            if len(turns) != W:
                continue
            lo_img, hi_img = image_runs(ids, image_token, [t["state"] for t in turns])[-1]
            lo, hi = turns[-2]["action"][-1] + 1, turns[-1]["action"][-1] + 1
            cur.clear()
            with torch.no_grad():
                model(**inp, logits_to_keep=1)
            out = {}
            for j, s in enumerate(sites):
                h = cur[j][-(hi_img - lo_img):] if j == merger else cur[j][lo:hi]
                x = (h / s.scale).abs()
                out[j] = torch.where(x > ACTIVATION_THRESHOLD, x, torch.zeros_like(x))
            yield frame_class(a.ref / "replay" / f"{rows[i]['n']:06d}.jpg"), out

    dose_v = {d: [] for d in a.doses}
    for d in a.doses:
        energy.set_dose(cost_scale=d, noise_scale=d)
        dose_v[d] = [energy._dose_values(s) for s in sites]  # drive, cost, decay, expl

    # pass 1: each neuron's mean activity over the stretch (the fixed point's input)
    sums, count = {}, 0
    for _, out in stream():
        for j, x in out.items():
            sums[j] = x.sum(0) if j not in sums else sums[j] + x.sum(0)
        count_j = {j: x.shape[0] for j, x in out.items()}
        count += 1
        for j, n_ in count_j.items():
            sums.setdefault(("n", j), 0)
            sums[("n", j)] += n_
    mean_x = {j: sums[j] / sums[("n", j)] for j in range(len(sites))}

    # pass 2: the integrator, linear, per dose and start; carry e across decisions
    gen = torch.Generator(device=a.device).manual_seed(a.seed)
    e = {(d, st, j): None for d in a.doses for st in STARTS for j in range(len(sites))}
    acc = defaultdict(lambda: [0.0, 0.0, 0])  # (dose, start, group, class) -> up, down, entries
    for cls, out in stream():
        for j, x in out.items():
            T, N = x.shape
            for d in a.doses:
                drive, cost, decay, expl = dose_v[d][j]
                al = 1.0 - decay
                t_ = torch.arange(T, device=a.device, dtype=torch.float32)
                P = torch.tril(al ** (t_[:, None] - t_[None, :]).clamp(min=0))  # P[t, s] = a^(t-s), s <= t
                pw = al ** (t_ + 1)[:, None]  # a^(t+1): the carried state's weight
                noise = torch.randn(T, N, device=a.device, generator=gen) * expl
                Py = P @ (drive - cost * x + noise)
                Pc = P @ (decay * 1.0 - cost * (x - mean_x[j]) + noise)  # mean moved onto the setpoint: fixed point 1
                for st in STARTS:
                    e0 = e[(d, st, j)]
                    if e0 is None:
                        e0 = (torch.zeros(N, device=a.device) if st == "rest" else
                              (drive - cost * mean_x[j]) / decay if st == "equilibrium" else
                              torch.ones(N, device=a.device))
                    et = pw * e0 + (Pc if st == "trained" else Py)
                    e[(d, st, j)] = et[-1]
                    k = acc[(d, st, group[j], cls)]
                    k[0] += float((et >= 2).float().sum())
                    k[1] += float((et <= -2).float().sum())
                    k[2] += T * N
    for h in handles:
        h.remove()
    with open(a.out, "a") as fh:
        for (d, st, g, cls), (up, down, n_) in sorted(acc.items()):
            row = {"ref": str(a.ref), "start_n": a.start, "decisions": count, "dose": d, "start": st,
                   "group": g, "class": cls, "forced_up": round(up / n_, 6), "forced_down": round(down / n_, 6)}
            fh.write(json.dumps(row) + "\n")
            if g in ("mlp", "attn", "embed", "merger"):
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
