"""How much the learner's energy changes each site's neurons and the tether's target, per dose (CPU or GPU).

    python tools/probes/energy_target_probe.py --ref RUN --calibration CAL.json --out OUT.jsonl \
        --doses 0.33 1 3 10 33 [--windows 16] [--device cpu]

Question (user, 2026-12-16): the actor at dose 33 mashes keys and the mouse instead of playing; is the
learner's fixed:33 over-set too? The learner runs that dose on every site, the input sites (token
embeddings, vision merger) included, and its tether target is the next frame's embeddings (hs[0]) from a
forward with energy on: the target carries energy's fired and shut-off neurons (outputs h * gate + const).

Energy as the trainer's: the calibration's site means and per-site multipliers (apply_calibration),
set_dose(cost=d, noise=d), starting at rest each window (an actor at dose 0 hands the learner a resting
state). Gameplay windows of RUN (W turns: frames and the actor's actions), the last turn measured. Per
dose: per site, the share of the last frame's image-token entries energy changed (its output against
the module's own output, hooks around energy's); and the tether target's change on that frame,
||hs0_on - hs0_off|| / ||hs0_off|| over its image tokens, against a forward with energy off.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from behavior_stats import frame_class  # noqa: E402
from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.actor_objective import (  # noqa: E402
    apply_calibration, apply_rates, image_runs, io_modules, make_energy, site_modules, turn_positions,
)
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", type=Path, required=True, help="a run whose gameplay frames and actions are replayed")
    ap.add_argument("--calibration", type=Path, required=True, help="the learner's --energy-calibration file")
    ap.add_argument("--doses", type=float, nargs="+", default=[0.33, 1, 3, 10, 33])
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--window", type=int, default=4, help="turns per window; the last is measured")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--energy-rates", type=Path, default=None,
                    help="per-neuron setpoints (history/tools/energy_calibrate.py --rates-out), floor/ceiling as per-site "
                         "quantiles --rate-floor-q / --rate-ceiling-q")
    ap.add_argument("--rate-floor-q", type=float, default=0.001)
    ap.add_argument("--rate-ceiling-q", type=float, default=0.999)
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
    for i in ok:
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

    cal = json.loads(a.calibration.read_text())
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    image_token = model.config.image_token_id
    mlp, attn = site_modules(model)
    mods = list(mlp) + list(attn) + list(io_modules(model))  # make_energy's site order
    names = [s["name"] for s in cal["sites"]]
    raw: dict[int, torch.Tensor] = {}
    post: dict[int, torch.Tensor] = {}

    def grab(store, i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            store[i] = h.detach().reshape(-1, h.shape[-1]).clone()
        return f

    # the module's own output (registered before energy's hook) and the output energy hands on (after)
    pre_h = [m.register_forward_hook(grab(raw, i)) for i, m in enumerate(mods)]
    energy = make_energy(model, cal["means"]["mlp"], cal["means"]["attn"], io_means=cal["means"]["io"])
    apply_calibration(energy, cal)
    if a.energy_rates is not None:
        apply_rates(energy, torch.load(a.energy_rates), a.rate_floor_q, a.rate_ceiling_q, quantiles=True)
    post_h = [m.register_forward_hook(grab(post, i)) for i, m in enumerate(mods)]
    merger = len(mods) - 1

    inputs = []
    for s0 in starts:
        inp = render(rows[s0:s0 + W])
        ids = inp["input_ids"][0].tolist()
        turns = turn_positions(ids, tok, prefill="<|action_start|")
        if len(turns) == W:
            inputs.append((inp, image_runs(ids, image_token, [t["state"] for t in turns])[-1]))
    clean = []
    energy.enabled = False
    with torch.no_grad():
        for inp, (lo, hi) in inputs:
            out = model(**inp, output_hidden_states=True, logits_to_keep=1)
            clean.append(out.hidden_states[0][0, lo:hi].float())
    energy.enabled = True
    for d in a.doses:
        energy.set_dose(cost_scale=d, noise_scale=d)
        changed = [0.0] * len(mods)
        target = []
        with torch.no_grad():
            for w_i, (inp, (lo, hi)) in enumerate(inputs):
                energy.begin_step(seed=a.seed * 1000 + w_i, at_rest=True)
                out = model(**inp, output_hidden_states=True, logits_to_keep=1)
                energy.end_step()
                for i in range(len(mods)):
                    r_, p_ = raw[i], post[i]
                    sl = slice(-(hi - lo), None) if i == merger else slice(lo, hi)  # merger: image tokens only
                    changed[i] += float((r_[sl] != p_[sl]).float().mean())
                hs0 = out.hidden_states[0][0, lo:hi].float()
                target.append(float((hs0 - clean[w_i]).norm() / clean[w_i].norm()))
        n = len(inputs)
        row = {"dose": d, "rates": a.energy_rates is not None, "windows": n, "target_rel_change": round(sum(target) / n, 5),
               "changed": {nm: round(c / n, 5) for nm, c in zip(names, changed)}}
        L = len(mlp)
        summ = {"embed": row["changed"]["embed"], "merger": row["changed"]["merger"],
                "mlp_mean": round(sum(changed[:L]) / L / n, 5), "attn_mean": round(sum(changed[L:2 * L]) / L / n, 5),
                "mlp_max": round(max(changed[:L]) / n, 5)}
        print(json.dumps({"dose": d, "target_rel_change": row["target_rel_change"], **summ}), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    for h in pre_h + post_h + energy.handles:
        h.remove()


if __name__ == "__main__":
    main()
