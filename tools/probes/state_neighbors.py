"""Which layer's state finds the right recurring moments, and does the agent remember what it tried there?
GPU to embed (once, cached), then CPU.

    python tools/probes/state_neighbors.py RUN [RUN ...] [--checkpoint CK] --cache emb.npz --out sn.jsonl

Question (user, 2026-12-14): the empowerment reward from history (TODO_intrinsic_rl.md) treats other
actions taken in similar states as the counterfactuals. Which state finds those states: one frame of
death screen should be near any other, and a death screen with Respawn highlighted far from one
without, while water and jiggling hearts should not matter. Same pass, same neighbours: the repeat
rate, room for the surprise addition (bend_proofs/empowered_escape law 4).

Embedding: --per-run decisions sampled from each run. Each one is rendered as the trainer's window
(--window decisions, each user turn after the first opening with the previous frame's query slots),
ending at its own frame's user turn with the generation prompt: the state the policy acts from. Two
readings per layer (embedding output and each of the 24 layers): the last token, and the mean over
the frame's image tokens. Also an 80x45 grey thumbnail (the pixel baseline).

Labels from the frame (CPU, fixed for the 640x360 replay): world (HUD drawn, menu_share.in_world);
death (the "You Died!" text against a reference mask, concepts/death_text_mask.npy: over the 12 trap
runs every frame is at IoU > 0.9 or < 0.3); death_hl (death with Respawn's outline white, ~1% of death
frames, so --hl-extra more are added per run); menu (everything else). Purity's chance uses the sampled
shares, so the added highlighted frames are counted in it.

Per layer and reading, cosine kNN (--k) over neighbours from another run or > --gap-s apart:
  purity: per label, the share of neighbours with the same label; skill = (purity - chance) / (1 -
    chance), chance = the label's share; macro mean over labels.
  highlight: on death frames only (neighbours among death frames), the same for death vs death_hl.
  repeat rate: per decision, its --k nearest earlier states in the same run (> --gap-s before). The
    actions taken there that changed nothing (change after, lag 2, below --tau in units of D as in
    action_effect.py) form the set I. repeat = this action is in I. Nulls: habit (the run's own action
    frequencies summed over I: picking by habit, no memory of here) and uniform (|I| over all actions
    seen). Near the habit null = nothing remembers "tried this here".
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from menu_share import in_world  # noqa: E402

KEY_STEPS = 6
TEXT = (slice(86, 114), slice(248, 388))  # "You Died!" on the 640x360 replay
REF = Path(__file__).resolve().parent / "concepts" / "death_text_mask.npy"


def death_mask(a: np.ndarray) -> np.ndarray:
    return a[TEXT].min(2) > 200


def label(path: Path, ref: np.ndarray, hl) -> str:
    im = Image.open(path).convert("RGB")
    a = np.asarray(im, dtype=np.float32)
    m = death_mask(a)
    if (m & ref).sum() / max(1, (m | ref).sum()) > 0.5:
        return "death_hl" if hl(a) else "death"
    return "world" if in_world(im) else "menu"


def action_id(text: str) -> str | None:
    """Keys pressed (sorted set) and the mouse move bucketed: idle, small, or a big move's direction."""
    body = text.split("<|action_start|>")[-1].split("<|action_end|>")[0].lstrip(">")
    parts = body.split(";")
    head = parts[0].split()
    if len(head) < 2:
        return None
    try:
        dx, dy = float(head[0]), float(head[1])
    except ValueError:
        return None
    keys = sorted({k for p in parts[1:1 + KEY_STEPS] for k in p.split()})
    s = abs(dx) + abs(dy)
    mouse = "idle" if s < 3 else "small" if s < 20 else ("R" if dx > 0 else "L") if abs(dx) >= abs(dy) else ("D" if dy > 0 else "U")
    return mouse + ":" + "+".join(keys)


def thumb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L").resize((80, 45)), dtype=np.float32)


def embed(a, runs, samples, model_path):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    from gamescaling_trainer import assistant_content
    from sili_quartz.rl.continual import load_checkpoint
    from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt
    from sili_quartz.streaming.query_slots import QuerySlots, runs_of

    proc = AutoProcessor.from_pretrained(model_path)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, dtype=torch.float32).to(a.device).eval()
    if a.checkpoint is not None:
        load_checkpoint(model, a.checkpoint)
    query = QuerySlots(model, tok, a.query_pool)
    image_id = model.config.image_token_id
    grids: dict = {}

    def grid(img):
        if img.size not in grids:
            grids[img.size] = proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
        return grids[img.size]

    last, img_mean = [], []
    with torch.no_grad():
        for k, (ri, i) in enumerate(samples):
            run, rows = runs[ri]
            frames = [Image.open(run / "replay" / f"{r['n']:06d}.jpg").convert("RGB") for r in rows[i - a.window + 1:i + 1]]
            msgs, prev = [{"role": "system", "content": [{"type": "text", "text": system}]}], None
            for j, img in enumerate(frames):
                slots = query.text(grid(prev)) if prev is not None else ""
                msgs.append({"role": "user", "content": [{"type": "text", "text": slots + USER_TEXT}, {"type": "image", "image": img}]})
                if j < len(frames) - 1:
                    msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(rows[i - a.window + 1 + j])}]})
                prev = img
            inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to(a.device)
            query.reset()
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            ia, ib = runs_of(inp["input_ids"][0].tolist(), image_id)[-1]
            last.append(torch.stack([h[0, -1] for h in hs]).half().cpu().numpy())
            img_mean.append(torch.stack([h[0, ia:ib].mean(0) for h in hs]).half().cpu().numpy())
            if k % 200 == 0:
                print(f"embedded {k}/{len(samples)}", file=sys.stderr, flush=True)
    return np.stack(last), np.stack(img_mean)


def knn(X: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k most cosine-similar allowed neighbours per row (-1 where fewer exist)."""
    X = X - X.mean(0)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    S = X @ X.T
    S[~allowed] = -np.inf
    idx = np.argsort(-S, axis=1)[:, :k]
    ok = np.take_along_axis(S, idx, 1) > -np.inf
    return np.where(ok, idx, -1)


def purity(nb: np.ndarray, lab: np.ndarray, rows: np.ndarray) -> dict:
    out, skills = {}, []
    for c in np.unique(lab[rows]):
        sel = rows[lab[rows] == c]
        hits = [np.mean(lab[n[n >= 0]] == c) for n in nb[sel] if (n >= 0).any()]
        if not hits:
            continue
        chance = float(np.mean(lab[rows] == c))
        p = float(np.mean(hits))
        sk = (p - chance) / max(1 - chance, 1e-9)
        out[c] = {"n": int(len(sel)), "purity": round(p, 3), "chance": round(chance, 3), "skill": round(sk, 3)}
        skills.append(sk)
    out["macro_skill"] = round(float(np.mean(skills)), 3) if skills else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--per-run", type=int, default=400)
    ap.add_argument("--hl-extra", type=int, default=60, help="highlighted death frames added per run (they are ~1%%)")
    ap.add_argument("--label-every", type=int, default=3, help="stride of the scan that finds them")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--query-pool", type=int, default=2)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--gap-s", type=float, default=60.0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from gamescaling_trainer import read_rows

    rng = random.Random(a.seed)
    ref = np.load(REF)
    hl = highlight_fn()
    runs, samples = [], []
    for ri, run in enumerate(a.runs):
        rows = read_rows(run / "actor.jsonl", run / "replay")
        runs.append((run, rows))
        cand = [i for i in range(a.window - 1, len(rows) - 2)]
        pick = set(rng.sample(cand, min(a.per_run, len(cand))))
        hl_found = [i for i in cand[::a.label_every]
                    if label(run / "replay" / f"{rows[i]['n']:06d}.jpg", ref, hl) == "death_hl" and i not in pick]
        pick |= set(rng.sample(hl_found, min(a.hl_extra, len(hl_found))))
        samples += [(ri, i) for i in sorted(pick)]
        print(f"{run.name}: {len(rows)} decisions, {len(hl_found)} highlighted found", file=sys.stderr, flush=True)
    print(f"{len(samples)} samples from {len(runs)} runs", file=sys.stderr, flush=True)

    # per-sample metadata (CPU)
    D_early = []
    for run, rows in runs:
        T = np.array([r["t"] for r in rows])
        sel = [i for i in range(len(rows)) if T[i] < T[0] + 900][::10]
        for i in sel:
            j = int(np.searchsorted(T, T[i] + 60))
            if j < len(rows):
                D_early.append(np.abs(thumb(run / "replay" / f"{rows[i]['n']:06d}.jpg") - thumb(run / "replay" / f"{rows[j]['n']:06d}.jpg")).mean())
    D = float(np.median(D_early))
    lab, t, rid, act, change, pix = [], [], [], [], [], []
    for ri, i in samples:
        run, rows = runs[ri]
        p = lambda r: run / "replay" / f"{r['n']:06d}.jpg"  # noqa: E731
        lab.append(label(p(rows[i]), ref, hl))
        t.append(rows[i]["t"])
        rid.append(ri)
        act.append(action_id(rows[i].get("text") or "") if rows[i].get("parsed") else None)
        x = thumb(p(rows[i]))
        pix.append(x.ravel())
        consec = rows[i + 2]["n"] - rows[i]["n"] == 2
        change.append(float(np.abs(thumb(p(rows[i + 2])) - thumb(p(rows[i + 1]))).mean() / D) if consec else np.nan)
    lab, t, rid, change, pix = np.array(lab), np.array(t), np.array(rid), np.array(change), np.stack(pix)
    print(json.dumps({"D": round(D, 2), "labels": dict(Counter(lab.tolist()))}), flush=True)

    if a.cache.exists():
        z = np.load(a.cache)
        last, img_mean = z["last"], z["img_mean"]
    else:
        last, img_mean = embed(a, runs, samples, a.model)
        np.savez(a.cache, last=last, img_mean=img_mean)

    n = len(samples)
    allowed = (rid[:, None] != rid[None, :]) | (np.abs(t[:, None] - t[None, :]) > a.gap_s)
    np.fill_diagonal(allowed, False)
    death = np.isin(lab, ["death", "death_hl"])
    allowed_death = allowed & death[:, None] & death[None, :]
    past = (rid[:, None] == rid[None, :]) & (t[None, :] < t[:, None] - a.gap_s)
    every = np.arange(n)
    habit = {ri: Counter(x for x, r in zip(act, rid) if r == ri and x) for ri in range(len(runs))}
    space = len({x for x in act if x})

    def repeat(nb):
        hits, h0, u0, m = 0, 0.0, 0.0, 0
        for s in range(n):
            if act[s] is None:
                continue
            I = {act[j] for j in nb[s] if j >= 0 and act[j] and change[j] < a.tau}
            if not I:
                continue
            tot = sum(habit[rid[s]].values())
            hits += act[s] in I
            h0 += sum(habit[rid[s]][x] for x in I) / tot
            u0 += len(I) / space
            m += 1
        return {"scored": m, "rate": round(hits / m, 3) if m else None,
                "habit_null": round(h0 / m, 3) if m else None, "uniform_null": round(u0 / m, 3) if m else None}

    def report(name, X):
        nb = knn(X, allowed, a.k)
        row = {"reading": name, "purity": purity(nb, lab, every)}
        if death.sum() >= 2 * a.k:
            row["highlight"] = purity(knn(X, allowed_death, a.k), lab, np.flatnonzero(death))
        row["repeat"] = repeat(knn(X, past, a.k))
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps({"checkpoint": str(a.checkpoint) if a.checkpoint else "base", **row}) + "\n")

    report("pixels", pix)
    for l in range(last.shape[1]):
        report(f"last_L{l}", last[:, l].astype(np.float32))
        report(f"img_L{l}", img_mean[:, l].astype(np.float32))


def highlight_fn():
    """Respawn highlighted: its outline turns white (calibrated on the trap runs' death screens)."""
    def hl(a: np.ndarray) -> bool:
        return float(a[HL_ROWS, HL_COLS].mean(2).mean()) > HL_THRESH
    return hl


# Respawn's top outline (rows 199-200): 124 normally (5th-95th percentile 124-125 over 3827 death frames of
# the 12 trap runs), 170-193 highlighted (hover or Tab; checked by eye), ~30 while the buttons fade in.
HL_ROWS, HL_COLS, HL_THRESH = slice(199, 201), slice(175, 465), 150.0


if __name__ == "__main__":
    main()
