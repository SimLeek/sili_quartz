"""State empowerment through the input tether: how much the choice of action changes what the model
predicts it will see next (Klyubin, Polani and Nehaniv 2005). GPU.

    python tools/probes/empowerment_check.py --calib RUN --checkpoint CK \
        --set world:RUN_A:0:10 --set stuck:RUN_B:100:120 [--probes 6] --out e.jsonl

Question (user, 2026-12-14): how much does the agent's chosen action affect its input, and does that
mark the stuck runs (acting on a death screen that ignores it)? action_effect.py measures what actions
did to the screen; this reads what the model expects them to do. Where the two disagree, the model
misreads its own control.

Reads the tether the current runs train (--tether tokens with --query-pool, PerTokenTether.step_slots):
the turn after action t opens with one query slot per k x k cell of frame t, and the average of the
first --tether-chunk layers' outputs at those slots predicts frame t+1's input (layer 0, the same
cells pooled). The slots come after the action, so the prediction can depend on it.

1. Calibration, on --first decisions of --calib with their real next frames: per dimension, the
   tether's error variance sigma2 (and its skill against copy, 1 - mse / copy mse: about 0 means the
   tether has not learned and every reading below is noise-limited).
2. For each state of each --set label:RUN:from_min:to_min (--states sampled), the conversation of its
   --window - 1 preceding decisions as played, then its frame, then each of --probes probe actions
   (fixed, drawn once from --calib, not from the policy), then the slots. Per cell and dimension, the
   Gaussian channel 1/2 log(1 + spread over probes / sigma2), summed: total nats, and the largest
   single cell (control can be local: a cursor, a button outline).
A screen that ignores input should give the same prediction for every probe, about 0.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402
from sili_quartz.streaming.query_slots import QUERY_POOL, QuerySlots, merged_grid, pool_cells, runs_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--first", type=int, default=300, help="calibration decisions (from the run's start)")
    ap.add_argument("--set", action="append", required=True, help="label:RUN:from_min:to_min")
    ap.add_argument("--states", type=int, default=24)
    ap.add_argument("--probes", type=int, default=6)
    ap.add_argument("--tether-chunk", type=int, default=4, help="layers averaged (the trainer's --tether-chunk)")
    ap.add_argument("--query-pool", type=int, default=QUERY_POOL)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    rng = random.Random(a.seed)
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    if a.checkpoint is not None:
        load_checkpoint(model, a.checkpoint)
    query = QuerySlots(model, tok, a.query_pool)
    image_id = model.config.image_token_id
    grids: dict = {}

    def grid(img):
        if img.size not in grids:
            grids[img.size] = proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
        return grids[img.size]

    def forward(turns, tail: bool):
        """turns: [(frame, assistant content)] rendered as the trainer's window (each turn after the first
        opens with the previous frame's slots); tail: end with the last frame's slots. Returns (ids, hidden)."""
        msgs, prev = [{"role": "system", "content": [{"type": "text", "text": system}]}], None
        for img, content in turns:
            slots = query.text(grid(prev)) if prev is not None else ""
            msgs.append({"role": "user", "content": [{"type": "text", "text": slots + USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": content}]})
            prev = img
        if tail:
            msgs.append({"role": "user", "content": [{"type": "text", "text": query.text(grid(prev)) + USER_TEXT}]})
        inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)
        query.reset()
        hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
        return inp["input_ids"][0].tolist(), inp["image_grid_thw"], hs

    def column(hs, a_, b_):
        return torch.stack([hs[j + 1][0, a_:b_] for j in range(a.tether_chunk)]).mean(0).float()

    def frame(run: Path, r: dict):
        return Image.open(run / "replay" / f"{r['n']:06d}.jpg").convert("RGB")

    # 1. calibration: slot block i (after action i) predicts image run i + 1
    calib = read_rows(a.calib / "actor.jsonl", a.calib / "replay")[:a.first]
    err_sum, copy_sum, n_cells = None, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(calib) - a.window + 1, a.window):
            win = calib[i:i + a.window]
            ids, grid_thw, hs = forward([(frame(a.calib, r), assistant_content(r)) for r in win], tail=False)
            images, slots = runs_of(ids, image_id), query.slot_runs(ids)
            for s, (sa, sb) in enumerate(slots):
                nxt = [r_ for r_, (ia, _) in enumerate(images) if ia >= sb]
                if not nxt:
                    continue
                r_ = nxt[0]
                ia, ib = images[r_]
                pa, pb = images[r_ - 1]
                target = pool_cells(hs[0][0, ia:ib], *merged_grid(grid_thw[r_]), a.query_pool).float()
                copy = pool_cells(hs[0][0, pa:pb], *merged_grid(grid_thw[r_ - 1]), a.query_pool).float()
                pred = column(hs, sa, sb)
                if pred.shape != target.shape:
                    continue
                e = (pred - target).pow(2).sum(0)
                err_sum = e if err_sum is None else err_sum + e
                copy_sum += float((copy - target).pow(2).mean(1).sum())
                n_cells += pred.shape[0]
    sigma2 = err_sum / n_cells
    mse = float(sigma2.mean())
    copy_mse = copy_sum / n_cells
    pool = list(dict.fromkeys(assistant_content(r) for r in calib if r.get("parsed")))
    probes = rng.sample(pool, min(a.probes, len(pool)))
    head = {"checkpoint": str(a.checkpoint) if a.checkpoint else "base", "calib_cells": n_cells,
            "tether_mse": round(mse, 5), "copy_mse": round(copy_mse, 5),
            "tether_skill": round(1 - mse / max(copy_mse, 1e-12), 4), "probes": probes}
    print(json.dumps(head), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(head) + "\n")

    # 2. empowerment per state
    for spec in a.set:
        label, run, lo, hi = spec.split(":")
        run = Path(run)
        rows = read_rows(run / "actor.jsonl", run / "replay")
        t0 = rows[0]["t"]
        idx = [i for i, r in enumerate(rows) if float(lo) * 60 <= r["t"] - t0 < float(hi) * 60 and i >= a.window - 1]
        totals, cells_max = [], []
        with torch.no_grad():
            for i in sorted(rng.sample(idx, min(a.states, len(idx)))):
                hist = [(frame(run, r), assistant_content(r)) for r in rows[i - a.window + 1:i]]
                now = frame(run, rows[i])
                preds = []
                for p in probes:
                    ids, _, hs = forward(hist + [(now, p)], tail=True)
                    sa, sb = query.slot_runs(ids)[-1]
                    preds.append(column(hs, sa, sb))
                spread = torch.stack(preds).var(0, unbiased=True)  # (cells, d)
                cap = 0.5 * torch.log1p(spread / sigma2.clamp(min=1e-12))
                totals.append(float(cap.sum()))
                cells_max.append(float(cap.sum(1).max()))
        order = sorted(range(len(totals)), key=lambda j: totals[j])
        med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
        row = {"set": label, "run": run.name, "minutes": [float(lo), float(hi)], "states": len(totals),
               "nats_median": round(med(totals), 3), "nats_min": round(totals[order[0]], 3),
               "nats_max": round(totals[order[-1]], 3), "best_cell_nats_median": round(med(cells_max), 3)}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
