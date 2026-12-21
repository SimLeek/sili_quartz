"""Coverage: how many different scenes a run saw, how well its predictor predicts them, and the product.

    python tools/probes/coverage_probe.py --run RUN [--checkpoint CK|base|auto] --out cov.jsonl

The goal is a next-input predictor that is good across many situations (usable later
for other RL such as empowerment), so "played normally" is not the score:
- diversity: every replay frame, as 16x9 grey, is clustered greedily (a frame joins the
  nearest scene within --radius mean |pixel| difference, else starts a new one).
  effective_scenes = exp(entropy of the time spent per scene) (Hill number: fractional,
  not inflated by one-frame blips); also the raw scene count and the stream's LZMA bits
  per frame (a compression view of the same thing). Staring at a pause screen gives ~1.
- prediction: one event per scene (a frame of that scene and the next frame), up to
  --events scenes, the largest first; the checkpoint's chunk-1 columns (1x1 x depth:
  each patch's token vector averaged over layers 1-4) predict the next frame's input at
  each patch. skill = 1 - (column error / copy error), pooled over the scored scenes
  (each scene contributes one event): above 0 = that much better than copy, below 0 =
  worse. Also the per-scene mean (clipped to [-1, 1]), the per-scene gain over copy
  normalized by the input power (copy error - column error, / mean square of the input;
  averaged with each scene equal, no blow-up on still scenes), and the share of patches
  where the columns beat copy. (A ratio to copy's error explodes only on a scene that
  does not change, where copy's error is ~0.)
- coverage = max(skill, 0) x effective_scenes: scenes count only where the predictor beats
  copy (a worse-than-copy predictor scores 0; its skill is reported separately).
"""

from __future__ import annotations

import argparse
import json
import lzma
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.actor_objective import image_runs, turn_positions  # noqa: E402
from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def scenes(small: np.ndarray, radius: float) -> list[int]:
    """Greedy leader clustering of (N, D) frames: the scene index of each frame."""
    lead = np.empty((1024, small.shape[1]), dtype=np.float32)
    n = 0
    labels = []
    for f in small:
        if n:
            d = np.abs(lead[:n] - f).mean(1)
            k = int(d.argmin())
            if d[k] < radius:
                labels.append(k)
                continue
        if n == len(lead):
            lead = np.concatenate([lead, np.empty_like(lead)])
        lead[n] = f
        labels.append(n)
        n += 1
    return labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", default="auto", help="auto = the run's last checkpoint (base if none)")
    ap.add_argument("--radius", type=float, default=12.0, help="scene radius: mean |pixel| difference, 0-255")
    ap.add_argument("--events", type=int, default=120, help="scenes scored for prediction (largest first)")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rows = read_rows(a.run / "actor.jsonl", a.run / "replay")
    frames = [a.run / "replay" / f"{r['n']:06d}.jpg" for r in rows]
    keep = [i for i, f in enumerate(frames) if f.exists()]
    rows, frames = [rows[i] for i in keep], [frames[i] for i in keep]
    small = np.stack([np.asarray(Image.open(f).convert("L").resize((16, 9)), dtype=np.float32).ravel()
                      for f in frames])
    labels = scenes(small, a.radius)
    counts = np.bincount(labels)
    p = counts / counts.sum()
    eff = float(math.exp(-(p * np.log(p)).sum()))
    bits = 8 * len(lzma.compress(small.astype(np.uint8).tobytes(), preset=6)) / len(small)
    row = {"run": a.run.name, "frames": len(small), "radius": a.radius, "scenes": int(len(counts)),
           "effective_scenes": round(eff, 2), "lzma_bits_per_frame": round(bits, 1)}

    ck = a.checkpoint
    if ck == "auto":
        cks = sorted((a.run / "checkpoints").glob("step_*.pt"))
        ck = str(cks[-1]) if cks else "base"
    row["checkpoint"] = ck if ck == "base" else Path(ck).name

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    if ck != "base":
        load_checkpoint(model, ck)
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    image_token = model.config.image_token_id
    # one event per scene, the largest scenes first: a frame of the scene whose next row is consecutive
    order = np.argsort(-counts)
    first_of = {}
    for i, lab in enumerate(labels[:-1]):
        if lab not in first_of and rows[i + 1]["n"] == rows[i]["n"] + 1:
            first_of[lab] = i
    picks = [first_of[s] for s in order if s in first_of][:a.events]
    beats, errs, norm = [], [], []
    with torch.no_grad():
        for i in picks:
            msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
            for r, f in ((rows[i], frames[i]), (rows[i + 1], frames[i + 1])):
                msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                         {"type": "image", "image": Image.open(f).convert("RGB")}]})
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
            inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)
            ids = inp["input_ids"][0].tolist()
            turns = turn_positions(ids, tok, prefill="<|action_start|")
            if len(turns) != 2:
                continue
            (a1, b1), (a2, b2) = image_runs(ids, image_token, [t["state"] for t in turns])
            if b1 - a1 != b2 - a2:
                continue
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            # chunk 1's column at each frame-t patch (layers 1..chunk averaged) vs the next frame's input there
            x = torch.stack([hs[k + 1][0, a1:b1] for k in range(a.chunk)]).mean(0).float()
            y, c = hs[0][0, a2:b2].float(), hs[0][0, a1:b1].float()
            se, ce = (x - y).pow(2).mean(1), (c - y).pow(2).mean(1)
            beats.append(float((se < ce).float().mean()))
            errs.append((float(se.mean()), float(ce.mean())))
            # per scene, normalized by the scene's input power instead of copy's error: never divides by a
            # near-zero change, so it can be averaged with every scene counting equally
            norm.append(float((ce.mean() - se.mean()) / (y.pow(2).mean() + 1e-12)))
    # pooled over the scored scenes (one event each): a near-still scene, where copy's error is
    # ~0, cannot blow the ratio up; the per-scene mean (clipped to [-1, 1]) is reported beside it
    skill = 1.0 - sum(e for e, _ in errs) / max(sum(c for _, c in errs), 1e-12) if errs else 0.0
    per = [max(-1.0, min(1.0, 1.0 - e / max(c, 1e-12))) for e, c in errs]
    row.update({"scored_scenes": len(errs), "skill_vs_copy": round(skill, 4),
                "skill_per_scene_mean": round(float(np.mean(per)), 4) if per else None,
                "beats_copy_share": round(float(np.mean(beats)), 3) if beats else None,
                "gain_over_copy_per_power": round(float(np.mean(norm)), 6) if norm else None,
                "coverage": round(max(skill, 0.0) * eff, 3)})
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
