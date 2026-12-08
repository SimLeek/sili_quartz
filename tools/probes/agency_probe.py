"""Does the model tell what it caused from what happened? And does its "I" point at its own body?

    python tools/probes/agency_probe.py --runs RUN1,RUN2,... [--checkpoints base,PATH] \
        [--per-class 60] [--null 200] --out agency.jsonl

Question (user, 2026-12-08): the player may get no concept of self from Minecraft alone. Three
selves (TODO_intrinsic_rl.md, self-preservation section):
- the textual "I" from pretraining, which refers to a chat persona, not to the player;
- a minimal self, agency: "the changes I cause vs the changes that happen", which needs no other
  agents;
- a social self, which probably does need others.
This probe reads the first two from the state.

Frame pairs (n, n+1) from the runs' replays, both frames in the world (menu_share.in_world). Each
pair is read as the actor reads it: system prompt, frame n, its own action n (as text), frame
n+1. Classes, from action n:
- camera: mouse |dx| + |dy| >= 30, no movement keys (its mouse turned the view);
- walk: movement keys in >= 3 of 6 steps, mouse < 10;
- act: LB / RB in >= 3 steps, no movement, mouse < 10 (a local change it caused: a block cracking);
- still / world: no keys, mouse < 3, and action n-1 also no movement keys and mouse < 3 (nothing
  of its own is still playing out); pixel change in the bottom 30% (still) or the top 15% (world:
  the world changed without it) of those pairs.

Readings, per checkpoint, per block, at the last image's patches (mean) and the last token:
1. Agency from frames: leave-one-pair-out accuracy of the difference-of-means direction for
   act vs world, camera vs world, walk vs world, act vs still. act vs world is the key contrast:
   both are local changes, and only the cause differs.
2. Reliance on its own action: the same frame pairs with the action text swapped (camera / walk /
   act get a no-op; world / still get an LB action from the act class). Along the real-context
   direction, reliance = how far the swap moves each class toward the other, as a share of the
   class gap: 0 = the action text is ignored (the pixels decide), 1 = the text decides. acc_swap
   is the accuracy refit on swapped states (what the pixels alone give).
3. Text concepts (concepts/self.json, read as in concept_direction.py): agency (I caused this /
   it happened) and self vs other (matched sentences, only the agent differs), with the
   random-split null. Contrasts act-world, camera-world, act-still.

Prediction (2026-12-08): agency weak on base and stronger after action-aware prediction (10b);
self vs other near the null until something ties the model's words to its body.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "probes"))

from concept_direction import READS, analyse, cohens_d, direction, loo_accuracy, read_states  # noqa: E402
from layer_diversity_probe import parse_layers  # noqa: E402
from menu_share import in_world  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import (  # noqa: E402
    MINECRAFT_KEYS, MINECRAFT_RULES, NOOP_TEXT, USER_TEXT, build_system_prompt, parse_action)

MOVE = {"W", "A", "S", "D", "Space"}
USE = {"LB", "RB"}
CLASSES = ("camera", "walk", "act", "still", "world")
CONTRASTS = (("act", "world"), ("camera", "world"), ("walk", "world"), ("act", "still"))


# -- classes (unit-tested) -------------------------------------------------------------------


def classify(text: str, prev_text: str | None) -> str | None:
    """camera / walk / act / quiet (still or world, split later by pixel change) / None."""
    a = parse_action(text)
    if not a.parsed:
        return None
    mouse = abs(a.mouse[0]) + abs(a.mouse[1])
    mv = sum(1 for s in a.steps if set(s) & MOVE)
    use = sum(1 for s in a.steps if set(s) & USE)
    keys = [k for s in a.steps for k in s]
    if mouse >= 30 and mv == 0:
        return "camera"
    if mv >= 3 and mouse < 10:
        return "walk"
    if use >= 3 and mv == 0 and mouse < 10:
        return "act"
    if not keys and mouse < 3 and prev_text is not None:
        p = parse_action(prev_text)
        if p.parsed and abs(p.mouse[0]) + abs(p.mouse[1]) < 3 and not any(set(s) & MOVE for s in p.steps):
            return "quiet"
    return None


def pixel_change(a: Path, b: Path) -> float:
    x = np.asarray(Image.open(a).convert("L").resize((160, 90)), dtype=np.float32)
    y = np.asarray(Image.open(b).convert("L").resize((160, 90)), dtype=np.float32)
    return float(np.abs(x - y).mean())


def split_quiet(changes: list[float]) -> tuple[float, float]:
    """(still below this, world above this): bottom 30% and top 15% of the quiet pairs."""
    return float(np.percentile(changes, 30)), float(np.percentile(changes, 85))


def reliance(real_a: np.ndarray, real_b: np.ndarray, swap_a: np.ndarray, swap_b: np.ndarray) -> float:
    """Along the real-context direction a - b: how far swapping the action moves each class toward
    the other, as a share of the class gap (0 = ignored, 1 = the text decides)."""
    d = direction(real_a, real_b)
    ma, mb = real_a @ d, real_b @ d
    gap = float(ma.mean() - mb.mean())
    if abs(gap) < 1e-12:
        return float("nan")
    return float(((ma.mean() - (swap_a @ d).mean()) + ((swap_b @ d).mean() - mb.mean())) / (2 * gap))


# -- data -------------------------------------------------------------------------------------


def collect(runs: list[Path], per_class: int, seed: int = 0) -> dict[str, list[dict]]:
    pools: dict[str, list[dict]] = {c: [] for c in CLASSES}
    quiet: list[dict] = []
    for run in runs:
        rows = {}
        with open(run / "actor.jsonl") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    break
                rows[r["n"]] = r
        for n, r in rows.items():
            if n + 1 not in rows:
                continue
            a, b = run / "replay" / f"{n:06d}.jpg", run / "replay" / f"{n + 1:06d}.jpg"
            if not (a.exists() and b.exists()):
                continue
            c = classify(r["text"], rows[n - 1]["text"] if n - 1 in rows else None)
            if c is None:
                continue
            item = {"run": run.name, "n": n, "a": a, "b": b, "text": r["text"]}
            if c == "quiet":
                quiet.append(item)
            else:
                pools[c].append(item)
    rng = np.random.default_rng(seed)
    out = {}
    for c in ("camera", "walk", "act"):
        cand = [pools[c][i] for i in rng.permutation(len(pools[c]))]
        out[c] = [x for x in cand[: per_class * 4] if in_world(x["a"]) and in_world(x["b"])][:per_class]
    quiet = [x for x in quiet if in_world(x["a"]) and in_world(x["b"])]
    for x in quiet:
        x["change"] = pixel_change(x["a"], x["b"])
    if quiet:
        lo, hi = split_quiet([x["change"] for x in quiet])
        still = [x for x in quiet if x["change"] <= lo]
        world = [x for x in quiet if x["change"] >= hi]
        out["still"] = [still[i] for i in rng.permutation(len(still))[:per_class]]
        out["world"] = [world[i] for i in rng.permutation(len(world))[:per_class]]
    else:
        out["still"], out["world"] = [], []
    return out


@torch.no_grad()
def read_pair(model, proc, system: str, item: dict, action_text: str, rest: float = 0.0) -> dict:
    """{'mean', 'last'}: (layers, d) at frame n+1's patches and the last token, with frame n and the
    action in the context, as the actor sees it. rest: seconds idle first (P40 temperature)."""
    if rest:
        time.sleep(rest)
    fa, fb = Image.open(item["a"]).convert("RGB"), Image.open(item["b"]).convert("RGB")
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": USER_TEXT}, {"type": "image", "image": fa}]},
            {"role": "assistant", "content": [{"type": "text", "text": action_text}]},
            {"role": "user", "content": [{"type": "text", "text": USER_TEXT}, {"type": "image", "image": fb}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                   add_generation_prompt=True).to(model.device)
    ids = inp["input_ids"][0].tolist()
    img = model.config.image_token_id
    b = len(ids) - ids[::-1].index(img)  # end of the last image's tokens
    a = b
    while a > 0 and ids[a - 1] == img:
        a -= 1
    hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states[1:]
    return {"mean": np.stack([h[0, a:b].float().mean(0).cpu().numpy() for h in hs]),
            "last": np.stack([h[0, -1].float().cpu().numpy() for h in hs])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="comma list of run dirs whose replays are pooled")
    ap.add_argument("--checkpoints", default="base", help="comma list: base first, then checkpoint paths")
    ap.add_argument("--concepts", type=Path, default=Path(__file__).parent / "concepts" / "self.json")
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--null", type=int, default=200)
    ap.add_argument("--layers", default="1-99")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rest", type=float, default=0.25, help="seconds idle between forward passes (GPU temperature)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    runs = [Path(os.path.expanduser(r)) for r in a.runs.split(",")]
    sets = collect(runs, a.per_class)
    counts = {c: len(v) for c, v in sets.items()}
    print(json.dumps({"counts": counts}), flush=True)
    swap_pool = [x["text"] for x in sets["act"]] or [NOOP_TEXT]
    spec = json.loads(a.concepts.read_text())
    cks = a.checkpoints.split(",")
    if "base" in cks[1:]:
        raise SystemExit("--checkpoints: base must come first (checkpoints are loaded into the model in place)")

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    for ck in cks:
        if ck != "base":
            load_checkpoint(model, ck)
        real, swap = {}, {}
        for c, items in sets.items():
            if not items:
                continue
            r = [read_pair(model, proc, system, x, x["text"], a.rest) for x in items]
            s = [read_pair(model, proc, system, x, NOOP_TEXT if c in ("camera", "walk", "act")
                           else swap_pool[i % len(swap_pool)], a.rest) for i, x in enumerate(items)]
            real[c] = {k: np.stack([y[k] for y in r]) for k in READS}
            swap[c] = {k: np.stack([y[k] for y in s]) for k in READS}
        n_layers = next(iter(real.values()))["mean"].shape[1]
        layers = parse_layers(a.layers, n_layers)
        agency: dict = {}
        for read in READS:
            per = {}
            for l in layers:
                row = {}
                for x, y in CONTRASTS:
                    if x not in real or y not in real:
                        continue
                    ra, rb, sa, sb = real[x][read][:, l], real[y][read][:, l], swap[x][read][:, l], swap[y][read][:, l]
                    d = direction(ra, rb)
                    row[f"{x}-{y}"] = {"acc": round(loo_accuracy(ra, rb), 3), "acc_swap": round(loo_accuracy(sa, sb), 3),
                                       "d": round(cohens_d(ra @ d, rb @ d), 3), "reliance": round(reliance(ra, rb, sa, sb), 3)}
                per[l + 1] = row
            agency[read] = per
        text = {c: {r: np.stack([read_states(model, proc, system, text=t)[r] for t in ts]) for r in READS}
                for c, ts in spec["concepts"].items()}
        contrasts = [(x, y) for x, y in (("act", "world"), ("camera", "world"), ("act", "still")) if x in real and y in real]
        concepts = analyse(text, real, spec["directions"], contrasts, layers, a.null)
        row = {"runs": [r.name for r in runs], "checkpoint": ck if ck == "base" else Path(ck).name, "counts": counts,
               "frames": {c: [[x["run"], x["n"]] for x in v] for c, v in sets.items()},
               "agency": agency, "concepts": concepts}
        print(json.dumps({"checkpoint": row["checkpoint"], "counts": counts}), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
