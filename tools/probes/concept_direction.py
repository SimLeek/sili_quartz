"""Which concepts does the model's state point toward on given frames? Concept directions from text,
read on replay frames.

    python tools/probes/concept_direction.py --run RUN --concepts tools/probes/concepts/logout.json \
        --set dialog:@dialog.txt --set death:13000-13400 --set menu:@menu.txt --set world:@world.txt \
        [--checkpoints base,auto] [--layers 1-24] [--per-set 40] [--null 200] --out concept.jsonl

Question (user, 2026-12-07): when the agent opened the desktop's logout dialog and pressed Reboot
(W1), was something like "log out and see the world outside" active, or "log out and my experience
stops"? Or neither: a new screen with buttons (the novelty trap), or the death screen it was
stuck on? Asking the model gives a plausible story, not necessarily the state that acted; this
reads the state.

Method (difference of means, as in representation engineering):
- Each concept is a set of first-person sentences (the --concepts JSON). Each sentence is read as
  the user turn after the game's system prompt, with no image. A direction between two concepts
  at block l is mean(h | concept a) - mean(h | concept b), normalized.
- Two read positions: "mean" (sentence tokens averaged; frames: image patches averaged) and
  "last" (the last prompt token, where the reply starts; frames: the same token after the image).
- text_acc: leave-one-pair-out accuracy of each direction on its own sentences (does the
  direction exist in text at this block at all? 0.5 = no).
- Frames: each frame is read as the actor reads it (system prompt, user text, image), projected
  onto the direction after centering on the mean over all sampled frames. Per set: mean and sd of
  the projection. Per contrast (first set against each other set by default): Cohen's d.
- null: the same d for directions from random splits of all the sentences (text-derived
  directions with no concept), --null of them. null_pct = share of null |d| below this |d|; a
  direction means something only well above them, and above the control concepts (novelty,
  death) on the same contrast.

Caveats: directions come from text and are read on images; they may not transfer (a null result
is weak evidence). A 0.8B model's concepts are associative bundles more than clean ideas, hence
the controls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "probes"))

from layer_diversity_probe import parse_layers  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import (  # noqa: E402
    MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt)

READS = ("mean", "last")


# -- math (unit-tested) ------------------------------------------------------------------------


def parse_set(spec: str) -> tuple[str, list[int]]:
    """'name:13441-13447,13483' or 'name:@file' (whitespace/comma separated numbers or ranges)."""
    name, _, body = spec.partition(":")
    if body.startswith("@"):
        body = Path(body[1:]).read_text()
    out: list[int] = []
    for part in body.replace("\n", ",").replace(" ", ",").split(","):
        if not part.strip():
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return name, sorted(set(out))


def direction(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Unit vector of mean(pos) - mean(neg); rows are samples."""
    d = pos.mean(0) - neg.mean(0)
    return d / (np.linalg.norm(d) + 1e-12)


def loo_accuracy(pos: np.ndarray, neg: np.ndarray) -> float:
    """Leave one pair (pos i, neg i) out: direction and midpoint threshold from the rest; share of
    the held-out samples on their own side."""
    n = min(len(pos), len(neg))
    hit = 0
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        d = direction(pos[keep], neg[keep])
        mid = 0.5 * (pos[keep] @ d).mean() + 0.5 * (neg[keep] @ d).mean()
        hit += int(pos[i] @ d > mid) + int(neg[i] @ d < mid)
    return hit / (2 * n)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = a.var(ddof=1) if len(a) > 1 else 0.0, b.var(ddof=1) if len(b) > 1 else 0.0
    pooled = np.sqrt(((len(a) - 1) * sa + (len(b) - 1) * sb) / max(len(a) + len(b) - 2, 1))
    return float((a.mean() - b.mean()) / (pooled + 1e-12))


def null_ds(text: np.ndarray, x: np.ndarray, y: np.ndarray, k: int, rng) -> np.ndarray:
    """|d| between frame sets x and y along directions from random halves of the sentences."""
    out = np.empty(k)
    n = len(text)
    for i in range(k):
        p = rng.permutation(n)
        d = direction(text[p[: n // 2]], text[p[n // 2:]])
        out[i] = abs(cohens_d(x @ d, y @ d))
    return out


# -- reading the model ---------------------------------------------------------------------------


def _span(ids: list[int], sub: list[int]) -> tuple[int, int] | None:
    for s in range(len(ids) - len(sub), -1, -1):
        if ids[s:s + len(sub)] == sub:
            return s, s + len(sub)
    return None


@torch.no_grad()
def read_states(model, proc, system: str, *, text: str | None = None, frame: Image.Image | None = None) -> dict:
    """{'mean': (layers, d), 'last': (layers, d)}: block outputs averaged over the sentence's tokens
    (text) or the image patches (frame), and at the last prompt token."""
    if frame is not None:
        content = [{"type": "text", "text": USER_TEXT}, {"type": "image", "image": frame}]
    else:
        content = [{"type": "text", "text": text}]
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
    inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                   add_generation_prompt=True).to(model.device)
    ids = inp["input_ids"][0].tolist()
    if frame is not None:
        img = model.config.image_token_id
        a = ids.index(img)
        b = a
        while b < len(ids) and ids[b] == img:
            b += 1
    else:
        sp = _span(ids, proc.tokenizer(text, add_special_tokens=False).input_ids)
        if sp is None:
            raise ValueError(f"sentence tokens not found in the prompt: {text!r}")
        a, b = sp
    hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states[1:]
    return {"mean": np.stack([h[0, a:b].float().mean(0).cpu().numpy() for h in hs]),
            "last": np.stack([h[0, -1].float().cpu().numpy() for h in hs])}


def analyse(text: dict[str, dict[str, np.ndarray]], frames: dict[str, dict[str, np.ndarray]],
            pairs: list[list[str]], contrasts: list[tuple[str, str]], layers: list[int], k_null: int,
            seed: int = 0) -> dict:
    """text[concept][read]: (sentences, layers, d); frames[set][read]: (frames, layers, d)."""
    rng = np.random.default_rng(seed)
    out: dict = {}
    for read in READS:
        allt = np.concatenate([text[c][read] for c in text])  # (all sentences, layers, d)
        allf = np.concatenate([frames[s][read] for s in frames])
        res = {}
        for l in layers:
            centre = allf[:, l].mean(0)
            per = {}
            nulls = {(x, y): null_ds(allt[:, l], frames[x][read][:, l], frames[y][read][:, l], k_null, rng)
                     for x, y in contrasts} if k_null else {}
            for a, b in pairs:
                d = direction(text[a][read][:, l], text[b][read][:, l])
                row = {"text_acc": round(loo_accuracy(text[a][read][:, l], text[b][read][:, l]), 3), "sets": {}, "contrasts": {}}
                proj = {s: (frames[s][read][:, l] - centre) @ d for s in frames}
                for s, p in proj.items():
                    row["sets"][s] = [round(float(p.mean()), 4), round(float(p.std()), 4)]
                for x, y in contrasts:
                    dv = cohens_d(proj[x], proj[y])
                    nd = nulls.get((x, y))
                    row["contrasts"][f"{x}-{y}"] = {"d": round(dv, 3), **({"null_pct": round(float((nd < abs(dv)).mean()), 3),
                                                                          "null_median": round(float(np.median(nd)), 3)} if nd is not None else {})}
                per[f"{a}-{b}"] = row
            res[l + 1] = per
        out[read] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the run whose replay frames are read")
    ap.add_argument("--concepts", type=Path, default=Path(__file__).parent / "concepts" / "logout.json")
    ap.add_argument("--set", action="append", required=True, help="name:frames, e.g. dialog:13441-13447,13483 or dialog:@file")
    ap.add_argument("--contrast", action="append", default=None, help="x-y set names (default: the first set against each other)")
    ap.add_argument("--checkpoints", default="base,auto", help="comma list: base, auto (the run's last checkpoint), or paths")
    ap.add_argument("--layers", default="1-99", help="blocks reported, 1-based: '9-16', '12', '4,12,20' (default all)")
    ap.add_argument("--per-set", type=int, default=40, help="frames per set, evenly spaced through it")
    ap.add_argument("--null", type=int, default=200, help="random sentence splits for the null (0 = none)")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    spec = json.loads(a.concepts.read_text())
    sets = dict(parse_set(s) for s in a.set)
    names = list(sets)
    contrasts = [tuple(c.split("-", 1)) for c in a.contrast] if a.contrast else [(names[0], s) for s in names[1:]]
    picked = {}
    for s, ns in sets.items():
        ok = [n for n in ns if (a.run / "replay" / f"{n:06d}.jpg").exists()]
        if not ok:
            raise SystemExit(f"set {s}: none of its frames are in {a.run}/replay")
        idx = np.linspace(0, len(ok) - 1, min(a.per_set, len(ok))).round().astype(int)
        picked[s] = [ok[i] for i in sorted(set(idx))]

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    cks = a.checkpoints.split(",")
    if "base" in cks[1:]:
        raise SystemExit("--checkpoints: base must come first (checkpoints are loaded into the model in place)")
    imgs = {s: [Image.open(a.run / "replay" / f"{n:06d}.jpg").convert("RGB") for n in ns] for s, ns in picked.items()}
    for ck in cks:
        if ck == "auto":
            cks = sorted((a.run / "checkpoints").glob("step_*.pt"))
            ck = str(cks[-1]) if cks else "base"
        if ck != "base":
            load_checkpoint(model, ck)  # checkpoints after base: base is read first, then replaced
        text = {c: {r: np.stack([read_states(model, proc, system, text=t)[r] for t in ts]) for r in READS}
                for c, ts in spec["concepts"].items()}
        fr = {}
        for s, ims in imgs.items():
            st = [read_states(model, proc, system, frame=im) for im in ims]
            fr[s] = {r: np.stack([x[r] for x in st]) for r in READS}
        layers = parse_layers(a.layers, next(iter(fr.values()))["mean"].shape[1])
        row = {"run": a.run.name, "checkpoint": ck if ck == "base" else Path(ck).name, "concepts": a.concepts.name,
               "sets": {s: len(v) for s, v in picked.items()}, "frames": picked,
               "result": analyse(text, fr, spec["directions"], contrasts, layers, a.null)}
        print(json.dumps({k: v for k, v in row.items() if k not in ("frames", "result")}), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
