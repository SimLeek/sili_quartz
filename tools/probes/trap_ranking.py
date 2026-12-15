"""Does an empowerment estimator rank the actions in a trap state the right way round? GPU.

    python tools/probes/trap_ranking.py --death IMG --world IMG --calib RUN [--checkpoint CK] --out r.jsonl

The gate the trap law needs (bend_proofs/empowered_escape, TODO_intrinsic_rl.md, user 2026-12-15): in a
state with A actions, e of which change the screen, an explorer that keeps the actions its reward rates
above the state's mean picks the right one with probability TPR / (e TPR + (A - e) FPR), against 1/A for
uniform twitches: a gain g = TPR / (rho TPR + (1 - rho) FPR) per trap step (rho = e / A), the product
over the trap's steps for the whole trap. g > 1 exactly when TPR > FPR; a perfect ranking gives A / e.

Ground truth from the simulated death screen (sili_quartz/streaming/sim_screen.py), which can be reset:
every action of a fixed set is played from the same state, and "effective" = the frame differs from the
state's own frame, or the agent respawned (then the next frame is --world, a real post-respawn frame).
Two trap paths: keyboard (start --Tab--> Respawn focused --Enter/Space--> world) and mouse (cursor above
Respawn --down--> hovering --LB--> world).

Estimators, each a reward per (state, action) from the real next frame:
- tether: the probe form. The slot tether's prediction of the next frame's cells after each action;
  reward = log N(real | own prediction) - log mean_b N(real | prediction b) (the pointwise term of
  I(action; next input | state) with a Gaussian of the calibrated error). Cell weights, each from the
  calibration run (not the test states), 0 or 1 per cell: all cells; cells whose predicted change (vs
  copy) covaries positively with the real change (s > 0); the derived gate (empowered_escape law
  `snr_gain`): cells taken in order of s / v while each still raises the summed SNR S^2 / V, i.e. while
  2 S s V + s^2 V > S^2 v (S, V: the totals so far); and, for comparison, cells where the tether beats copy.
- hist_<layer> / hist_pixels: the history form. A bank of visits to random simulated states (cursor
  anywhere, either focus), one uniform-random action each, with the real change. For a test state, its
  --k nearest bank visits by the state reading; reward = log of the kernel density of the real change
  among those visits with the same action, minus among all of them.
- policy: log p of each action's tokens, the policy's own preference. Untrained for empowerment, so a
  baseline to compare after the empowerment arms, not a gate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import (KEY_VOCAB, MINECRAFT_KEYS, MINECRAFT_RULES, NOOP_TEXT,  # noqa: E402
                                               USER_TEXT, RobonetExecutor, build_system_prompt, parse_action)
from sili_quartz.streaming.query_slots import QUERY_POOL, QuerySlots, merged_grid, pool_cells, runs_of  # noqa: E402
from sili_quartz.streaming.sim_screen import RESPAWN, SimDeathScreen, _inside  # noqa: E402

MOVES = [(60, 0), (-60, 0), (0, 60), (0, -60), (250, 0), (-250, 0), (0, 250), (0, -250)]
# (name, cursor x, y as screen fractions, focus): the trap's steps and two off-path states
STATES = [("start", 0.99, 0.99, None), ("focused", 0.99, 0.99, 0), ("above", 0.5, 0.50, None),
          ("hovering", 0.5, 0.59, None), ("title_focused", 0.99, 0.99, 1)]
PATHS = {"keyboard": ["start", "focused"], "mouse": ["above", "hovering"]}


def action_text(dx: int = 0, dy: int = 0, key: str | None = None) -> str:
    """As the actor samples it: key held 2 of 6 steps."""
    slots = [key, key, None, None, None, None] if key else [None] * 6
    body = ";".join((f" {k} " if k else "   ") if i < 5 else (f" {k}" if k else "  ") for i, k in enumerate(slots))
    return f"<|action_start|>{dx} {dy} 0 ;{body}<|action_end|>"


def actions() -> list[str]:
    return [action_text()] + [action_text(dx, dy) for dx, dy in MOVES] + [action_text(key=k) for k in sorted(KEY_VOCAB)]


def sim_at(death: Path, x: float, y: float, focus):
    s = SimDeathScreen(death, cursor=(x, y))
    s.focus = focus
    s.t0 = time.time() - 10.0  # buttons enabled
    s._render()
    return s


def play(sim, text: str):
    """The sim after the action, on a copy (sim.done: respawned)."""
    s = copy.deepcopy(sim)
    RobonetExecutor(s, step_s=0.0).execute(parse_action(text))
    return s


def on_path(name: str, s) -> bool:
    """The action took the trap's right step: respawned, or reached the path's next state."""
    return s.done or (name == "start" and s.focus == 0) or (name == "above" and _inside(RESPAWN, s.x, s.y))


def thumb(arr: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(arr).convert("L").resize((160, 90)), dtype=np.float32).ravel() / 255.0


def gain(r: np.ndarray, eff: np.ndarray) -> dict:
    """TPR / FPR of 'reward above the state's mean' for effective / ineffective actions, and g."""
    A, e = len(r), int(eff.sum())
    if e in (0, A):
        return {"A": A, "e": e, "tpr": None, "fpr": None, "g": None}
    hi = r > r.mean()
    tpr, fpr = float(hi[eff].mean()), float(hi[~eff].mean())
    rho = e / A
    den = rho * tpr + (1 - rho) * fpr
    return {"A": A, "e": e, "tpr": round(tpr, 4), "fpr": round(fpr, 4), "g": round(tpr / den, 4) if den > 0 else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--death", type=Path, required=True, help="death screen screenshot (sim base)")
    ap.add_argument("--world", type=Path, required=True, help="a real frame just after respawn")
    ap.add_argument("--calib", type=Path, required=True, help="run whose first decisions calibrate the tether")
    ap.add_argument("--first", type=int, default=300)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--tether-chunk", type=int, default=4)
    ap.add_argument("--query-pool", type=int, default=QUERY_POOL)
    ap.add_argument("--window", type=int, default=3, help="turns per context: window - 1 idle turns on the same screen")
    ap.add_argument("--layers", default="3,10,18")
    ap.add_argument("--bank-states", type=int, default=150)
    ap.add_argument("--bank-visits", type=int, default=3000)
    ap.add_argument("--k", type=int, default=600)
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
    layers = [int(v) for v in a.layers.split(",")]
    world = Image.open(a.world).convert("RGB").resize((640, 360))
    grids: dict = {}

    def grid(img):
        if img.size not in grids:
            grids[img.size] = proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
        return grids[img.size]

    def render(turns, tail: bool, gen: bool = False):
        msgs, prev = [{"role": "system", "content": [{"type": "text", "text": system}]}], None
        for img, content in turns:
            slots = query.text(grid(prev)) if prev is not None else ""
            msgs.append({"role": "user", "content": [{"type": "text", "text": slots + USER_TEXT},
                                                     {"type": "image", "image": img}]})
            if content is not None:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": content}]})
            prev = img
        if tail:
            msgs.append({"role": "user", "content": [{"type": "text", "text": query.text(grid(prev)) + USER_TEXT}]})
        inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=gen, return_dict=True,
                                       return_tensors="pt").to(a.device)
        query.reset()
        return inp

    def column(hs, s0, s1):
        return torch.stack([hs[j + 1][0, s0:s1] for j in range(a.tether_chunk)]).mean(0).float()

    def cells0(hs, ids, thw, r_):
        ia, ib = runs_of(ids, image_id)[r_]
        return pool_cells(hs[0][0, ia:ib], *merged_grid(thw[r_]), a.query_pool).float()

    target_cache: dict = {}

    def target(img: Image.Image):
        """Layer-0 cells of a frame (the tether's target): context-free, so one forward per distinct frame."""
        h = hashlib.md5(img.tobytes()).hexdigest()
        if h not in target_cache:
            inp = render([(img, None)], tail=False)
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            target_cache[h] = cells0(hs, inp["input_ids"][0].tolist(), inp["image_grid_thw"], 0)
        return target_cache[h]

    # 1. calibration on the run's own frames: per cell and dim, error variance v and the covariance s between
    # the predicted change (prediction - copy) and the real change (target - copy)
    calib = read_rows(a.calib / "actor.jsonl", a.calib / "replay")[:a.first]
    fr = lambda r: Image.open(a.calib / "replay" / f"{r['n']:06d}.jpg").convert("RGB")  # noqa: E731
    err = cov = errc = None
    n = 0
    with torch.no_grad():
        for i in range(0, len(calib) - 6 + 1, 6):
            win = calib[i:i + 6]
            inp = render([(fr(r), assistant_content(r)) for r in win], tail=False)
            ids, thw = inp["input_ids"][0].tolist(), inp["image_grid_thw"]
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            images, slots = runs_of(ids, image_id), query.slot_runs(ids)
            for (sa, sb) in slots:
                nxt = [j for j, (ia, _) in enumerate(images) if ia >= sb]
                if not nxt:
                    continue
                t = cells0(hs, ids, thw, nxt[0])
                c = cells0(hs, ids, thw, nxt[0] - 1)
                p = column(hs, sa, sb)
                if p.shape != t.shape:
                    continue
                e_, cv, ec = (p - t).pow(2), (p - c) * (t - c), (c - t).pow(2)
                err, cov, errc = (e_, cv, ec) if err is None else (err + e_, cov + cv, errc + ec)
                n += 1
    v, s, vcopy = err / n, cov / n, errc / n  # (cells, d)
    sc, vc = s.sum(1), v.sum(1)  # per cell
    snr_gate, S, V = torch.zeros_like(sc), 0.0, 0.0
    for c in torch.argsort(-(sc / vc.clamp(min=1e-12))).tolist():
        si, vi = float(sc[c]), float(vc[c])
        if si <= 0 or (V > 0 and 2 * S * si * V + si * si * V <= S * S * vi):
            break
        snr_gate[c], S, V = 1.0, S + si, V + vi
    cell = lambda m: m.float()[:, None].expand_as(v)  # noqa: E731
    weights = {"all": torch.ones_like(v), "signal_pos": cell(sc > 0), "snr_gate": cell(snr_gate > 0),
               "beats_copy": cell(vc <= vcopy.sum(1))}
    head = {"checkpoint": str(a.checkpoint) if a.checkpoint else "base", "calib_turns": n, "cells": int(len(sc)),
            "cells_signal_pos": int((sc > 0).sum()), "cells_snr_gate": int(snr_gate.sum()),
            "cells_beats_copy": int((vc <= vcopy.sum(1)).sum()),
            "snr_all": round(float(sc.sum()) ** 2 / float(vc.sum()), 4), "snr_gate": round(S * S / max(V, 1e-12), 4)}
    print(json.dumps(head), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(head) + "\n")

    # the action tags are plain text (several tokens); find them by their "action" + "_start" / "_end" + "|" pairs
    start_pair = tok.encode("<|action_start|>", add_special_tokens=False)[2:4]
    end_pair = tok.encode("<|action_end|>", add_special_tokens=False)[3:5]
    acts = actions()
    act_ids = {t: j for j, t in enumerate(acts)}
    idle = action_text()

    def state_reading(img):
        """Hidden state at the end of the user turn (generation prompt), chosen layers; window - 1 idle turns."""
        inp = render([(img, idle)] * (a.window - 1) + [(img, None)], tail=False, gen=True)
        hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
        return {L: hs[L][0, -1].float().cpu().numpy() for L in layers}

    # 2. the bank: visits to random simulated states, one random action each, with the real change
    with torch.no_grad():
        bank_states = []
        for _ in range(a.bank_states):
            sim = sim_at(a.death, rng.random(), rng.random(), rng.choice([None, 0, 1]))
            img = Image.fromarray(sim.frame)
            bank_states.append((sim, state_reading(img), thumb(sim.frame)))
        visits = []
        for _ in range(a.bank_visits):
            si = rng.randrange(len(bank_states))
            t = rng.choice(acts)
            s_ = play(bank_states[si][0], t)
            nxt = thumb(np.asarray(world)) if s_.done else thumb(s_.frame)
            visits.append((si, act_ids[t], nxt - bank_states[si][2]))
    bank_d = np.stack([d for _, _, d in visits])
    bank_a = np.array([j for _, j, _ in visits])
    bank_si = np.array([si for si, _, _ in visits])
    sub = bank_d[rng.sample(range(len(bank_d)), min(500, len(bank_d)))]
    sq = (sub * sub).sum(1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * sub @ sub.T, 0.0))
    bw = float(np.median(dist[dist > 1e-6])) if (dist > 1e-6).any() else 1.0  # most actions change nothing

    def kde(x, D):
        return float(np.mean(np.exp(-np.sum((D - x) ** 2, axis=1) / (2 * bw * bw)))) + 1e-12

    def hist_rewards(reading_of, test_reading, deltas):
        R0 = np.stack([reading_of(bs) for bs in bank_states])
        R, q = R0 - R0.mean(0), test_reading - R0.mean(0)
        sim_ = (R @ q) / (np.linalg.norm(R, axis=1) * np.linalg.norm(q) + 1e-8)
        order = np.argsort(-sim_[bank_si], kind="stable")[:a.k]  # visits ranked by their state's similarity
        out, missing = np.zeros(len(acts)), 0
        for j, d in enumerate(deltas):
            same = order[bank_a[order] == j]
            if len(same) == 0:
                missing += 1
                continue
            out[j] = math.log(kde(d, bank_d[same])) - math.log(kde(d, bank_d[order]))
        return out, missing

    # 3. test states
    results = {}
    with torch.no_grad():
        for name, x, y, focus in STATES:
            sim = sim_at(a.death, x, y, focus)
            now = Image.fromarray(sim.frame)
            nexts, eff, right = [], [], []
            for t in acts:
                s_ = play(sim, t)
                nexts.append(world if s_.done else Image.fromarray(s_.frame))
                eff.append(s_.done or not np.array_equal(s_.frame, sim.frame))
                right.append(on_path(name, s_))
            eff = np.array(eff)
            # tether predictions and policy log p, one forward per action
            hist = [(now, idle)] * (a.window - 1)
            preds, logp = [], []
            for t in acts:
                inp = render(hist + [(now, t)], tail=True)
                ids = inp["input_ids"][0].tolist()
                st = max(i for i in range(len(ids) - 1) if ids[i:i + 2] == start_pair)  # "action", "_start"
                en = next(i for i in range(st, len(ids) - 1) if ids[i:i + 2] == end_pair) + 1  # "_end", "|"
                out = model(**inp, output_hidden_states=True, logits_to_keep=len(ids) - st)
                sa, sb = query.slot_runs(ids)[-1]
                preds.append(column(out.hidden_states, sa, sb))
                lg = torch.log_softmax(out.logits[0].float(), -1)  # row i predicts token st + 1 + i
                logp.append(float(sum(lg[i - st - 1, ids[i]] for i in range(st + 1, en + 1))))
            P = torch.stack(preds)  # (A, cells, d)
            T = torch.stack([target(im) for im in nexts])
            row = {"state": name, "A": len(acts), "e": int(eff.sum()), "right": [acts[j] for j in np.flatnonzero(right)]}
            for wname, w in weights.items():
                # log N(T_a | P_b) up to a constant, weighted per cell/dim
                wv = (w / v.clamp(min=1e-12))[None]
                ll = -0.5 * (T.pow(2) * wv).sum((1, 2))[:, None] + torch.einsum("acd,bcd->ab", T, wv * P) \
                     - 0.5 * (wv * P.pow(2)).sum((1, 2))[None]
                r = (ll.diagonal() - (torch.logsumexp(ll, 1) - math.log(len(acts)))).cpu().numpy()
                row[f"tether_{wname}"] = gain(r, eff)
            reading = state_reading(now)
            deltas = [thumb(np.asarray(im)) - thumb(sim.frame) for im in nexts]
            for L in layers:
                r, miss = hist_rewards(lambda bs, L=L: bs[1][L], reading[L], deltas)
                row[f"hist_L{L}"] = {**gain(r, eff), "no_same_action": miss}
            r, miss = hist_rewards(lambda bs: bs[2], thumb(sim.frame), deltas)
            row["hist_pixels"] = {**gain(r, eff), "no_same_action": miss}
            lp = np.array(logp)
            row["policy"] = gain(lp, eff)
            row["policy_right_rank"] = [int((lp > lp[j]).sum()) + 1 for j in np.flatnonzero(right)]
            row["policy_right_mass"] = round(float(np.exp(lp[right] - np.logaddexp.reduce(lp)).sum()), 5) if any(right) else None
            results[name] = row
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    est = [k for k in results["start"] if k.startswith(("tether_", "hist_")) or k == "policy"]
    for path, steps in PATHS.items():
        trap = {"path": path, "steps": steps}
        for k in est:
            gs = [results[s_][k]["g"] for s_ in steps]
            trap[k] = round(math.prod(gs), 4) if all(g is not None for g in gs) else None
        print(json.dumps(trap), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(trap) + "\n")


if __name__ == "__main__":
    main()
