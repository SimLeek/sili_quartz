"""Per-site activation density and how the energy dose fits it (GPU, no energy applied).

    python tools/probes/energy_calibration_probe.py --ref RUN --out cal.jsonl [CHECKPOINT]

Question (user, 2026-12-11): the input side, and layers near it, are dense and hard to predict and the
middle layers sparse, so one cost per unit and a drive tied to the site mean may not fit every layer.
Energy's dose per site: drive = cost * site mean, decay = drive / 40, so a neuron whose mean |activity|
is r times the site mean settles at energy 40 (1 - r): calm (inside the +-2 fire / shut-off limits) only
for r in (0.95, 1.05), on the setpoint (1) at r = 0.975, exhausted above, forced to fire below.

Run's windows (frames and actions replayed, as energy_site_probe), menu and gameplay frames, energy
off. Per site (MLP and attention outputs per layer, token embeddings, vision merger) and token kind
(the last frame's image tokens; the turn's action tokens), from per-neuron mean |activity| over those
tokens: density (share of entries above 0.1 x the site mean, the KL's threshold), r quantiles (each
neuron's mean over the site mean the run used), the share of neurons the dose leaves exhausted
(r > 1.05) or firing (r < 0.95), and r50: the drive multiplier that would put the median neuron on the
setpoint (drive x r50 / 0.975 ... i.e. the site mean the median neuron sees). One JSON line per class.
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

from sili_quartz.rl.actor_objective import image_runs, io_modules, site_modules, turn_positions  # noqa: E402
from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def quant(t: torch.Tensor, q: float) -> float:
    return float(torch.quantile(t.float(), q))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", default="base")
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--windows", type=int, default=30, help="per class")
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
    means = json.loads((a.ref / "energy_means.json").read_text())
    W = a.window
    ok = [i for i in range(len(rows) - W) if rows[i + W - 1]["n"] - rows[i]["n"] == W - 1]
    random.Random(a.seed).shuffle(ok)
    picked: dict[str, list[int]] = {"menu": [], "play": []}
    for i in ok:
        c = frame_class(a.ref / "replay" / f"{rows[i + W - 1]['n']:06d}.jpg")
        if c in picked and len(picked[c]) < a.windows:
            picked[c].append(i)
        if all(len(v) >= a.windows for v in picked.values()):
            break

    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    if a.checkpoint != "base":
        load_checkpoint(model, a.checkpoint)
    mlp, attn = site_modules(model)
    emb, merger = io_modules(model)
    L = len(mlp)
    names = [f"mlp{l}" for l in range(L)] + [f"attn{l}" for l in range(L)] + ["embed", "merger"]
    mods = list(mlp) + list(attn) + [emb, merger]
    # the site means the run's energy used, in raw activation units (make_energy: MLP site l scaled to
    # mlp_means[l]; attention site l to attn_means[l]; the input sites to their own io means)
    site_mean = list(means["mlp"]) + list(means["attn"]) + [None, None]
    captured: dict[int, torch.Tensor] = {}

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[i] = h.detach().float().reshape(-1, h.shape[-1]).abs()
        return f

    handles = [m.register_forward_hook(hook(i)) for i, m in enumerate(mods)]

    def render(win):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for r in win:
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    image_token = model.config.image_token_id
    for cls, starts in picked.items():
        # per site, per token kind: running sums of per-neuron |activity| and of active entries
        sums = {k: [None] * len(mods) for k in ("img", "act", "all")}
        act_n = {k: [0.0] * len(mods) for k in ("img", "act", "all")}
        tok_n = {k: [0] * len(mods) for k in ("img", "act", "all")}
        used = 0
        with torch.no_grad():
            for s0 in starts:
                win = rows[s0:s0 + W]
                inp = render(win)
                ids = inp["input_ids"][0].tolist()
                turns = turn_positions(ids, tok, prefill="<|action_start|")
                if len(turns) != W:
                    continue
                captured.clear()
                model(**inp, logits_to_keep=1)
                lo, hi = image_runs(ids, image_token, [t["state"] for t in turns])[-1]
                act = torch.tensor(turns[-1]["action"], device=a.device)
                for i in range(len(mods)):
                    h = captured.get(i)
                    if h is None:
                        continue
                    if names[i] == "merger":  # rows are the window's image tokens; the last frame's last
                        parts = {"img": h[-(hi - lo):], "all": h}
                    else:
                        parts = {"img": h[lo:hi], "act": h[act], "all": h}
                    ref = site_mean[i] if site_mean[i] is not None else float(h.mean())
                    for k, x in parts.items():
                        s = x.sum(0)
                        sums[k][i] = s if sums[k][i] is None else sums[k][i] + s
                        act_n[k][i] += float((x > 0.1 * ref).float().sum())
                        tok_n[k][i] += x.shape[0]
                used += 1
        out = {"checkpoint": a.checkpoint, "class": cls, "windows": used, "sites": {}}
        for i, nm in enumerate(names):
            row = {}
            ref_all = None
            if sums["all"][i] is not None:
                ref_all = float(sums["all"][i].sum() / (tok_n["all"][i] * sums["all"][i].numel()))
            ref = site_mean[i] if site_mean[i] is not None else ref_all  # input sites: their own mean
            for k in ("img", "act", "all"):
                if sums[k][i] is None or not tok_n[k][i]:
                    continue
                per_neuron = sums[k][i] / tok_n[k][i]  # each neuron's mean |activity| over these tokens
                r = per_neuron / ref
                row[k] = {"density": round(act_n[k][i] / (tok_n[k][i] * per_neuron.numel()), 4),
                          "r10": round(quant(r, 0.1), 3), "r50": round(quant(r, 0.5), 3),
                          "r90": round(quant(r, 0.9), 3), "r_mean": round(float(r.mean()), 3),
                          "exhausted": round(float((r > 1.05).float().mean()), 4),
                          "firing": round(float((r < 0.95).float().mean()), 4)}
            row["ref_used"] = round(ref, 5) if ref is not None else None
            out["sites"][nm] = row
        print(json.dumps({"class": cls, "windows": used}), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(out) + "\n")
    for h in handles:
        h.remove()


if __name__ == "__main__":
    main()
