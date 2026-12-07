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
- diversity[l]: block l's patch-mean output over all sampled frames; the effective number of
  directions they span, exp(entropy of the covariance's normalized eigenvalues) (1 = every frame
  the same direction; up to the number of frames); participation[l] is the order-2 version,
  tr(C)^2 / tr(C^2). No clustering radius to tune. Both depend only on the spectrum's shape, so
  spreading the same content over more neurons (duplicated units) does not raise them; only
  new content does.

Separating "the data changed" from "the encoder changed" (TODO_intrinsic_rl.md): run the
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
from sili_quartz.streaming.gamescaling import (  # noqa: E402
    MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt)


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


@torch.no_grad()
def block_outputs(model, proc, system: str, frame: Image.Image) -> list[torch.Tensor]:
    """Each block's output (n_layers tensors of (patches, d)) at the frame's image tokens."""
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
    hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
    return [h[0, a:b].float() for h in hs[1:]]


def layer_stats(model, proc, system: str, pairs: list[tuple[Image.Image, Image.Image]]) -> dict:
    """change[l] and diversity[l] for every block over (frame t, frame t+1) pairs."""
    change, pooled = None, []
    for f0, f1 in pairs:
        h0, h1 = block_outputs(model, proc, system, f0), block_outputs(model, proc, system, f1)
        c = [float(((y - x).norm(dim=1) / (x.norm(dim=1) + 1e-6)).mean()) for x, y in zip(h0, h1)]
        change = c if change is None else [u + v for u, v in zip(change, c)]
        pooled.append(np.stack([x.mean(0).cpu().numpy() for x in h0]))
    n = len(pairs)
    pooled = np.stack(pooled)  # (frames, layers, d)
    return {"change": [round(v / n, 4) for v in change],
            "diversity": [round(effective_directions(pooled[:, l]), 2) for l in range(pooled.shape[1])],
            "participation": [round(participation_ratio(pooled[:, l]), 2) for l in range(pooled.shape[1])]}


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
    imgs = [(Image.open(x).convert("RGB"), Image.open(y).convert("RGB")) for x, y in pairs]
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
