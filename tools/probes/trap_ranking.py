"""Does an empowerment estimator rank the actions in a trap state the right way round? GPU.

    python tools/probes/trap_ranking.py --death IMG --world IMG --calib RUN --pool RUN [--pool RUN] \
        [--checkpoint CK] --out r.jsonl

The gate the trap law needs (bend_proofs/empowered_escape, TODO_intrinsic_rl.md, user 2026-12-15): in a
state with A actions, e of which change the screen, an explorer that keeps the actions its reward rates
above the state's mean picks the right one with probability TPR / (e TPR + (A - e) FPR), against 1/A for
uniform twitches: a gain g = TPR / (rho TPR + (1 - rho) FPR) per trap step (rho = e / A), the product
over the trap's steps for the whole trap. g > 1 exactly when TPR > FPR; a perfect ranking gives A / e.

Ground truth from the simulated death screen (sili_quartz/streaming/sim_screen.py), which can be reset:
every action of a fixed set is played from the same state, and "effective" = the frame differs from the
state's own frame, or the agent respawned (then the next frame is --world, a real post-respawn frame).
Actions per test state: 83 canonical ones (idle, 8 moves, each key held) plus --sampled actions drawn from
the --pool runs' own logs (continuous mouse moves, several keys over 6 steps), as the actor takes them.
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
- effect_noop / effect_head: no counterfactuals (user, 2026-12-15). The action's own prediction against one
  baseline prediction, both from turns the agent actually has: reward = log N(real | prediction after the
  action) - log N(real | baseline). Baselines: noop = the same model's prediction after the idle action
  ("had I done nothing"; in a run only the idle turns train it); head = a small head on the hidden state
  just before the action tokens (the prefill's end), trained on --head-turns logged turns of the --calib
  run to predict the next frame's cells without the action: the average outcome under the policy, so
  repeating the usual action earns about 0 (an agent meant to learn its world may want reward there).
- surprise: -log N(real | prediction after the action), and the sums effect + 0.5 surprise. effect_noop +
  surprise = -log N(real | noop prediction), reported as noop_dev.
Retry check (--retry-tries > 0): surprise should fade when an action is retried and its outcome learned
(empowered_escape law 4), the effect term should not. Per trap state, --retry-cands actions (half effective)
are tried --retry-tries times at random with one tether step after each (LoRA on the first --tether-chunk
layers, Adam --retry-lr), the rewards of each try read before its step; means by effective and by try
number (1st, 2nd, 3rd+). Single-state ranking cannot show law 4's gain; this shows whether its premise holds.
Also per state, right_gain: the share of the right action(s) (those that advance the trap) among the
actions rated above the state's mean, over their share among all actions. g counts any screen change.
The history form (a bank of logged visits instead of a prediction) is in
history/tools/probes/trap_ranking2.py: at or below chance (docs/results/2026-12-15-trap-ranking.md).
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


def right_gain(r: np.ndarray, right: np.ndarray):
    """Share of the right actions among those rated above the state's mean, over their share among all."""
    if not right.any():
        return None
    hi = r > r.mean()
    if not hi.any():
        return 0.0
    return round(float((right & hi).sum() / hi.sum()) / float(right.mean()), 4)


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
    ap.add_argument("--pool", type=Path, action="append", required=True, help="runs whose logged actions are sampled")
    ap.add_argument("--sampled", type=int, default=120, help="logged actions added to the canonical ones per state")
    ap.add_argument("--head-turns", type=int, default=3000, help="--calib turns (after --first) that train the head")
    ap.add_argument("--head-rank", type=int, default=64)
    ap.add_argument("--head-steps", type=int, default=3000)
    ap.add_argument("--retry-tries", type=int, default=60)
    ap.add_argument("--retry-cands", type=int, default=24)
    ap.add_argument("--retry-lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8, help="--retry LoRA rank (the trainer's default)")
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
    canon = actions()
    idle = action_text()
    # the action pool: logged actions of the --pool runs (no thoughts), as the model sees them
    pool = []
    for run in a.pool:
        for r in read_rows(run / "actor.jsonl", run / "replay"):
            if r.get("parsed") and not r.get("think_text"):
                pool.append(assistant_content(r))
    pool = list(dict.fromkeys(pool))

    def llg(T, P, var):
        """log N(T | P, var) per row, without the 2 pi constant. T, P: (..., cells, d); var: (cells, d)."""
        return -0.5 * ((T - P).pow(2) / var).sum((-2, -1)) - 0.5 * torch.log(var).sum()

    def pre_action(ids):
        """Index of the prefill's last token ("<|action_start|" ends it) for each action after the system prompt."""
        return [i + 2 for i in range(len(ids) - 1) if ids[i:i + 2] == start_pair]

    # 1b. the no-action head: hidden state at the prefill's end -> the next frame's cells, as copy + a low-rank change
    rows_h = read_rows(a.calib / "actor.jsonl", a.calib / "replay")[a.first:a.first + a.head_turns]
    Hs, Cs, Ts = [], [], []
    with torch.no_grad():
        for i in range(0, len(rows_h) - 6 + 1, 6):
            inp = render([(fr(r), assistant_content(r)) for r in rows_h[i:i + 6]], tail=False)
            ids, thw = inp["input_ids"][0].tolist(), inp["image_grid_thw"]
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            images = runs_of(ids, image_id)
            for q in pre_action(ids):
                k = [j for j, (ia, ib) in enumerate(images) if ib <= q]
                if not k or k[-1] + 1 >= len(images):
                    continue
                k = k[-1]
                c, t = cells0(hs, ids, thw, k), cells0(hs, ids, thw, k + 1)
                if c.shape != v.shape or t.shape != v.shape:
                    continue
                Hs.append(column(hs, q, q + 1)[0])
                Cs.append(c)
                Ts.append(t)
    Hh, Ch, Th = torch.stack(Hs), torch.stack(Cs), torch.stack(Ts)
    h_mu, h_sd = Hh.mean(0), Hh.std(0) + 1e-6
    n_tr = int(0.8 * len(Hh))  # later turns held out
    cells_n, d_n = v.shape
    nohead = torch.nn.Sequential(torch.nn.Linear(Hh.shape[1], a.head_rank), torch.nn.GELU(),
                                 torch.nn.Linear(a.head_rank, cells_n * d_n)).to(a.device)
    torch.nn.init.zeros_(nohead[2].weight)
    torch.nn.init.zeros_(nohead[2].bias)
    head_of = lambda h, c: c + nohead((h - h_mu) / h_sd).view(-1, cells_n, d_n)  # noqa: E731
    opt_h = torch.optim.AdamW(nohead.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state = float("inf"), None
    vinv = 1.0 / v.clamp(min=1e-12)
    for step_h in range(a.head_steps):
        j = torch.randint(0, n_tr, (128,), device=a.device)
        loss_h = ((head_of(Hh[j], Ch[j]) - Th[j]).pow(2) * vinv).mean()
        opt_h.zero_grad()
        loss_h.backward()
        opt_h.step()
        if step_h % 100 == 99 or step_h == a.head_steps - 1:
            with torch.no_grad():
                ho = float(((head_of(Hh[n_tr:], Ch[n_tr:]) - Th[n_tr:]).pow(2) * vinv).mean())
            if ho < best:
                best, best_state = ho, copy.deepcopy(nohead.state_dict())
    nohead.load_state_dict(best_state)
    nohead.requires_grad_(False)
    with torch.no_grad():
        v_head = (head_of(Hh[n_tr:], Ch[n_tr:]) - Th[n_tr:]).pow(2).mean(0).clamp(min=1e-6)
        copy_ho = float(((Ch[n_tr:] - Th[n_tr:]).pow(2) * vinv).mean())
    hrow = {"head_samples": len(Hh), "head_holdout": int(len(Hh) - n_tr), "head_err_over_tether": round(best, 4),
            "copy_err_over_tether": round(copy_ho, 4)}  # 1.0 = as good as the tether's own error
    print(json.dumps(hrow), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(hrow) + "\n")
    del Hh, Ch, Th, Hs, Cs, Ts

    # 2. test states
    results, retry_pool = {}, {}
    with torch.no_grad():
        for name, x, y, focus in STATES:
            sim = sim_at(a.death, x, y, focus)
            now = Image.fromarray(sim.frame)
            acts = canon + rng.sample(pool, min(a.sampled, len(pool)))
            nexts, eff, right = [], [], []
            for t in acts:
                s_ = play(sim, t)
                nexts.append(world if s_.done else Image.fromarray(s_.frame))
                eff.append(s_.done or not np.array_equal(s_.frame, sim.frame))
                right.append(on_path(name, s_))
            eff, right = np.array(eff), np.array(right)
            # tether predictions and policy log p, one forward per action
            hist = [(now, idle)] * (a.window - 1)
            preds, logp, h_now = [], [], None
            for t in acts:
                inp = render(hist + [(now, t)], tail=True)
                ids = inp["input_ids"][0].tolist()
                st = max(i for i in range(len(ids) - 1) if ids[i:i + 2] == start_pair)  # "action", "_start"
                en = next(i for i in range(st, len(ids) - 1) if ids[i:i + 2] == end_pair) + 1  # "_end", "|"
                out = model(**inp, output_hidden_states=True, logits_to_keep=len(ids) - st)
                if h_now is None:  # before the action: the same for every action
                    h_now = column(out.hidden_states, st + 2, st + 3)[0]
                sa, sb = query.slot_runs(ids)[-1]
                preds.append(column(out.hidden_states, sa, sb))
                lg = torch.log_softmax(out.logits[0].float(), -1)  # row i predicts token st + 1 + i
                logp.append(float(sum(lg[i - st - 1, ids[i]] for i in range(st + 1, en + 1))))
            P = torch.stack(preds)  # (A, cells, d)
            T = torch.stack([target(im) for im in nexts])
            row = {"state": name, "A": len(acts), "e": int(eff.sum()), "right": int(right.sum()),
                   "right_canonical": [acts[j] for j in np.flatnonzero(right[:len(canon)])]}
            for wname, w in weights.items():
                # log N(T_a | P_b) up to a constant, weighted per cell/dim
                wv = (w / v.clamp(min=1e-12))[None]
                ll = -0.5 * (T.pow(2) * wv).sum((1, 2))[:, None] + torch.einsum("acd,bcd->ab", T, wv * P) \
                     - 0.5 * (wv * P.pow(2)).sum((1, 2))[None]
                r = (ll.diagonal() - (torch.logsumexp(ll, 1) - math.log(len(acts)))).cpu().numpy()
                row[f"tether_{wname}"] = {**gain(r, eff), "right_gain": right_gain(r, right)}
            assert acts[0] == idle and not eff[0]
            lt = llg(T, P, v.clamp(min=1e-12))
            l0 = llg(T, P[0:1], v.clamp(min=1e-12))
            lh = llg(T, head_of(h_now[None], target(now)[None]), v_head)
            forms = {"effect_noop": lt - l0, "effect_head": lt - lh, "surprise": -lt, "noop_dev": -l0,
                     "effect_noop+0.5surprise": lt - l0 - 0.5 * lt, "effect_head+0.5surprise": lt - lh - 0.5 * lt}
            for fname, r in forms.items():
                r = r.cpu().numpy()
                row[fname] = {**gain(r, eff), "right_gain": right_gain(r, right)}
            retry_pool[name] = (sim, now, acts, nexts, eff)
            lp = np.array(logp)
            row["policy"] = {**gain(lp, eff), "right_gain": right_gain(lp, right)}
            row["policy_right_rank"] = [int((lp > lp[j]).sum()) + 1 for j in np.flatnonzero(right)]
            row["policy_right_mass"] = round(float(np.exp(lp[right] - np.logaddexp.reduce(lp)).sum()), 5) if any(right) else None
            results[name] = row
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    est = [k for k in results["start"] if isinstance(results["start"][k], dict) and "g" in results["start"][k]]
    for path, steps in PATHS.items():
        trap = {"path": path, "steps": steps}
        for k in est:
            for metric in ("g", "right_gain"):
                gs = [results[s_][k][metric] for s_ in steps]
                trap[f"{k}:{metric}"] = round(math.prod(gs), 4) if all(g is not None for g in gs) else None
        print(json.dumps(trap), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(trap) + "\n")


    # 3. retry check: rewards of each try before a tether step on it, with repeats
    if a.retry_tries <= 0:
        return
    from sili_quartz.rl.continual import ContinualLoRA, target_linears
    import re as _re
    early = {n: m for n, m in target_linears(model).items()
             if (mm := _re.search(r"language_model\.layers\.(\d+)\.", n)) and int(mm.group(1)) < a.tether_chunk}
    model.requires_grad_(False)
    lora = ContinualLoRA(early, rank=a.rank, seed=a.seed)
    var = v.clamp(min=1e-12)
    for name in [s_ for steps in PATHS.values() for s_ in steps]:
        sim, now, acts, nexts, eff = retry_pool[name]
        hist = [(now, idle)] * (a.window - 1)
        ie, ine = list(np.flatnonzero(eff)), list(np.flatnonzero(~eff))
        half = a.retry_cands // 2
        cands = rng.sample(ie, min(half, len(ie))) + rng.sample(ine, min(half, len(ine)))
        for b in lora.B.values():
            b.data.zero_()
        opt_r = torch.optim.Adam(lora.parameters(), lr=a.retry_lr)
        tries, seen = [], {}
        with torch.no_grad():
            inp = render(hist + [(now, idle)], tail=True)
            ids = inp["input_ids"][0].tolist()
            st = max(i for i in range(len(ids) - 1) if ids[i:i + 2] == start_pair)
            hs0 = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            mh = head_of(column(hs0, st + 2, st + 3), target(now)[None])[0]
        for _ in range(a.retry_tries):
            j = rng.choice(cands)
            seen[j] = seen.get(j, 0) + 1
            T_j = target(nexts[j])
            with torch.no_grad():
                inp0 = render(hist + [(now, idle)], tail=True)
                sa, sb = query.slot_runs(inp0["input_ids"][0].tolist())[-1]
                p0 = column(model(**inp0, output_hidden_states=True, logits_to_keep=1).hidden_states, sa, sb)
            inp = render(hist + [(now, acts[j])], tail=True)
            sa, sb = query.slot_runs(inp["input_ids"][0].tolist())[-1]
            p = column(model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states, sa, sb)
            with torch.no_grad():
                lt_, l0_, lh_ = float(llg(T_j, p, var)), float(llg(T_j, p0, var)), float(llg(T_j, mh, v_head))
            tries.append({"eff": bool(eff[j]), "nth": seen[j], "surprise": -lt_, "effect_noop": lt_ - l0_,
                          "effect_head": lt_ - lh_})
            loss_r = 0.5 * ((p - T_j).pow(2) / var).mean()
            opt_r.zero_grad()
            loss_r.backward()
            opt_r.step()
        summ = {"retry_state": name, "cands": len(cands), "tries": len(tries)}
        for e_ in (True, False):
            for bucket, ok in (("1st", lambda n_: n_ == 1), ("2nd", lambda n_: n_ == 2), ("3rd+", lambda n_: n_ >= 3)):
                sel = [t_ for t_ in tries if t_["eff"] == e_ and ok(t_["nth"])]
                key = f"{'eff' if e_ else 'ineff'}_{bucket}"
                summ[key] = {"n": len(sel), **{k: round(float(np.mean([t_[k] for t_ in sel])), 3) if sel else None
                                               for k in ("surprise", "effect_noop", "effect_head")}}
        print(json.dumps(summ), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(summ) + "\n")
    for b in lora.B.values():
        b.data.zero_()


if __name__ == "__main__":
    main()
