"""Where energy sits on a static screen, per site, across a run's checkpoints (GPU).

    python tools/probes/energy_site_probe.py --ref RUN --out sites.jsonl base RUN/checkpoints/step_000461.pt ...

Question (user, 2026-12-11): the agent sat in a menu for 91 minutes while the frame's setpoint
distance D fell. Energy should leave a static screen's input and output layers forced to fire or shut
off; only layers that can reach their own input (the middle, or the input side through the model's own
earlier tokens) could adapt. Which sites does the static screen actually leave far from the setpoint,
and which did training bring back?

One fixed set of the run's own windows (W turns: frames and the actor's actions, replayed) goes through
every checkpoint, so only the weights differ between columns. Windows ending on a menu frame and on a
gameplay frame (tools/behavior_stats.frame_class). Energy as the trainer's: the run's saved site means,
--dose, the input sites (token embeddings, vision merger) included, starting at rest. For the last turn:
per site, the mean |energy - setpoint| and the signed gap (energy - setpoint: above 0 under-active,
below 0 over-active) over its image tokens and over its action tokens; and D as the trainer computes it
(middle-weighted MLP and attention sites over the image tokens). One JSON line per checkpoint and class.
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
    energy_drive, image_runs, make_energy, measure_io_means, energy_reward_layer_weights, turn_positions,
)
from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="'base' or checkpoint files")
    ap.add_argument("--ref", type=Path, required=True, help="the run: its frames, actions and energy_means.json")
    ap.add_argument("--windows", type=int, default=40, help="per class")
    ap.add_argument("--window", type=int, default=4, help="turns per window; the last is measured")
    ap.add_argument("--dose", type=float, default=33.0)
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
    means = json.loads((a.ref / "energy_means.json").read_text())
    W = a.window
    ok = [i for i in range(len(rows) - W) if rows[i + W - 1]["n"] - rows[i]["n"] == W - 1]
    rng = random.Random(a.seed)
    rng.shuffle(ok)
    picked: dict[str, list[int]] = {"menu": [], "play": []}
    for i in ok:  # classify the measured (last) frame until both classes are full
        c = frame_class(a.ref / "replay" / f"{rows[i + W - 1]['n']:06d}.jpg")
        if c in picked and len(picked[c]) < a.windows:
            picked[c].append(i)
        if all(len(v) >= a.windows for v in picked.values()):
            break

    def render(win):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for r in win:
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    for ck in a.checkpoints:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
        if ck != "base":
            load_checkpoint(model, ck)
        n_layers = len(model.model.language_model.layers)
        image_token = model.config.image_token_id
        if means.get("io") is None:
            # the run's file has none: the actor writes it without --energy-io, and the trainer then ran
            # with no input-site energy (2026-12-11). Measured here as the trainer's fallback does, once,
            # on the first checkpoint given, so every column uses the same means.
            first = render(rows[picked["play"][0]:picked["play"][0] + W] if picked["play"] else rows[:W])
            means["io"] = measure_io_means(model, lambda: model(**first, logits_to_keep=1))
            print(json.dumps({"io_means_measured": means["io"], "on": ck}), flush=True)
        energy = make_energy(model, means["mlp"], means["attn"], io_means=means["io"])
        energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
        energy.trace_mode = "setpoint"
        n_sites = len(energy.sites)
        energy.trace_sites = set(range(n_sites))
        site_w = energy_reward_layer_weights(n_layers, "middle")
        merger = 2 * n_layers + 1 if n_sites > 2 * n_layers + 1 else None  # flat over image tokens only
        for cls, starts in picked.items():
            acc = {k: [0.0] * n_sites for k in ("img_dist", "img_gap", "act_dist", "act_gap")}
            d_mid, used = [], 0
            with torch.no_grad():
                for w_i, s0 in enumerate(starts):
                    win = rows[s0:s0 + W]
                    inp = render(win)
                    ids = inp["input_ids"][0].tolist()
                    turns = turn_positions(ids, tok, prefill="<|action_start|")
                    if len(turns) != W:
                        continue
                    energy.begin_step(seed=a.seed * 1000 + w_i, at_rest=True)
                    model(**inp, logits_to_keep=1)
                    runs = image_runs(ids, image_token, [t["state"] for t in turns])
                    lo, hi = runs[-1]
                    act = torch.tensor(turns[-1]["action"])
                    n_img = hi - lo
                    for i in range(n_sites):
                        tr, sg = energy.trace.get(i), energy.trace_signed.get(i)
                        if tr is None:
                            continue
                        if i == merger:  # positions are the window's image tokens; the last frame's are last
                            acc["img_dist"][i] += float(tr[-n_img:].mean())
                            acc["img_gap"][i] += float(sg[-n_img:].mean())
                            continue
                        acc["img_dist"][i] += float(tr[lo:hi].mean())
                        acc["img_gap"][i] += float(sg[lo:hi].mean())
                        acc["act_dist"][i] += float(tr[act].mean())
                        acc["act_gap"][i] += float(sg[act].mean())
                    d_mid.append(energy_drive({k: v for k, v in energy.trace.items() if k in site_w},
                                              [runs[-1]], site_w)[0])
                    energy.trace, energy.trace_signed = {}, {}
                    energy.end_step()
                    used += 1
            row = {"checkpoint": ck if ck == "base" else Path(ck).stem, "class": cls, "windows": used,
                   "n_layers": n_layers, "D_middle": round(sum(d_mid) / max(1, used), 4)}
            row.update({k: [round(x / max(1, used), 4) for x in v] for k, v in acc.items()})
            print(json.dumps({k: row[k] for k in ("checkpoint", "class", "windows", "D_middle")}), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
        for h in energy.handles:
            h.remove()
        del model, energy
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
