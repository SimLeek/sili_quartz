"""Trap ranking with actions as the actor takes them: does each empowerment reward rank the actions in a trap
state the right way round, when "same action" and "same state" must be similarities? GPU.

History (user 2026-12-15): the history form ranked the trap's actions at or below chance with similarity
matching (docs/results/2026-12-15-trap-ranking.md), and a live run's bank is too thin in any one trap to
feed it. Kept to check back on later; the prediction form and the policy live on in
tools/probes/trap_ranking.py, whose sim helpers this file imports.

    python history/tools/probes/trap_ranking2.py --death IMG --world IMG --calib RUN --pool RUN [--pool RUN] \
        [--checkpoint CK] --out r.jsonl

Follows trap_ranking.py (same simulated death screen, ground truth, trap paths and gain g; user 2026-12-15),
with three changes:
- Actions: the 83 canonical ones plus --sampled actions drawn from the --pool runs' own logs (continuous
  mouse moves, several keys over 6 steps). The bank's actions come from the same pool, plus canonical ones
  (twitch-like single keys).
- History form, by similarity: for a test (state, action) with its real change d, the --k bank visits whose
  state reading is closest; reward = log of the kernel density of d among them weighted by action
  similarity, minus among them unweighted (a Nadaraya-Watson p(d | s, a) / p(d | s)). Action similarity two
  ways: a hand-built vector (mouse x, y, scroll / 1000 and each key's share of the 6 steps) and the model's
  hidden state at the action tokens (layer --action-layer, mean over the tokens).
- State readings: raw layers, pixels, and an inverse-dynamics head (Never Give Up / E3B): phi = a small
  layer on the --id-layer reading, trained on the bank to predict the action vector from (phi(s), phi(s'));
  phi keeps what the action changes (focus, cursor) and can drop what it does not.
Also, per state: right_gain = the share of the right action(s) among those rated above the state's mean,
over their share among all actions: the gain on the trap's own step (g counts any screen change as effective).
Prediction form (tether, all cells and Bend law 5's gate) and the policy as in trap_ranking.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[3]  # history/tools/probes -> repo root
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "examples"))
sys.path.insert(0, str(_ROOT / "tools" / "probes"))

from gamescaling_trainer import assistant_content, read_rows  # noqa: E402
from trap_ranking import PATHS, STATES, actions, gain, on_path, play, sim_at, thumb  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import (KEY_VOCAB, MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT,  # noqa: E402
                                               build_system_prompt, parse_action)
from sili_quartz.streaming.query_slots import QUERY_POOL, QuerySlots, merged_grid, pool_cells, runs_of  # noqa: E402

KEYS = sorted(KEY_VOCAB)


def action_vec(text: str) -> np.ndarray:
    a = parse_action(text)
    v = np.zeros(3 + len(KEYS), dtype=np.float32)
    v[:3] = np.array(a.mouse, dtype=np.float32) / 1000.0
    for step in a.steps:
        for k in step:
            if k in KEYS:
                v[3 + KEYS.index(k)] += 1.0 / len(a.steps)
    return v


def right_gain(r: np.ndarray, right: np.ndarray):
    if not right.any():
        return None
    hi = r > r.mean()
    if not hi.any():
        return 0.0
    return round(float((right & hi).sum() / hi.sum()) / float(right.mean()), 4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--death", type=Path, required=True)
    ap.add_argument("--world", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--pool", type=Path, action="append", required=True, help="runs whose logged actions are sampled")
    ap.add_argument("--first", type=int, default=300)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--tether-chunk", type=int, default=4)
    ap.add_argument("--query-pool", type=int, default=QUERY_POOL)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--layers", default="3,10,18")
    ap.add_argument("--action-layer", type=int, default=10)
    ap.add_argument("--id-layer", type=int, default=10)
    ap.add_argument("--sampled", type=int, default=120, help="logged actions added to the canonical 83 per test state")
    ap.add_argument("--bank-states", type=int, default=200)
    ap.add_argument("--visits-per-state", type=int, default=8)
    ap.add_argument("--k", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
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
    start_pair = tok.encode("<|action_start|>", add_special_tokens=False)[2:4]
    end_pair = tok.encode("<|action_end|>", add_special_tokens=False)[3:5]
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

    def action_span(ids):
        st = max(i for i in range(len(ids) - 1) if ids[i:i + 2] == start_pair)
        en = next(i for i in range(st, len(ids) - 1) if ids[i:i + 2] == end_pair) + 1
        return st, en

    target_cache: dict = {}

    def target(img):
        h = hashlib.md5(img.tobytes()).hexdigest()
        if h not in target_cache:
            inp = render([(img, None)], tail=False)
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            target_cache[h] = cells0(hs, inp["input_ids"][0].tolist(), inp["image_grid_thw"], 0)
        return target_cache[h]

    reading_cache: dict = {}

    def state_reading(img):
        """Hidden state at the end of the user turn (generation prompt), all chosen layers + --id-layer."""
        h = hashlib.md5(img.tobytes()).hexdigest()
        if h not in reading_cache:
            idle = "<|action_start|>0 0 0 ;   ;   ;   ;   ;   ;  <|action_end|>"
            inp = render([(img, idle)] * (a.window - 1) + [(img, None)], tail=False, gen=True)
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            reading_cache[h] = {L: hs[L][0, -1].float().cpu().numpy() for L in set(layers) | {a.id_layer}}
        return reading_cache[h]

    def action_reading(img, text):
        idle = "<|action_start|>0 0 0 ;   ;   ;   ;   ;   ;  <|action_end|>"
        inp = render([(img, idle)] * (a.window - 1) + [(img, text)], tail=False)
        ids = inp["input_ids"][0].tolist()
        st, en = action_span(ids)
        hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
        return hs[a.action_layer][0, st:en + 1].mean(0).float().cpu().numpy()

    # 1. tether calibration (as trap_ranking.py): error variance v, signal s; law 5 gate
    calib = read_rows(a.calib / "actor.jsonl", a.calib / "replay")[:a.first]
    fr = lambda r: Image.open(a.calib / "replay" / f"{r['n']:06d}.jpg").convert("RGB")  # noqa: E731
    err = cov = None
    n = 0
    with torch.no_grad():
        for i in range(0, len(calib) - 6 + 1, 6):
            inp = render([(fr(r), assistant_content(r)) for r in calib[i:i + 6]], tail=False)
            ids, thw = inp["input_ids"][0].tolist(), inp["image_grid_thw"]
            hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
            images = runs_of(ids, image_id)
            for (sa, sb) in query.slot_runs(ids):
                nxt = [j for j, (ia, _) in enumerate(images) if ia >= sb]
                if not nxt:
                    continue
                t, c, p = cells0(hs, ids, thw, nxt[0]), cells0(hs, ids, thw, nxt[0] - 1), column(hs, sa, sb)
                if p.shape != t.shape:
                    continue
                e_, cv = (p - t).pow(2), (p - c) * (t - c)
                err, cov = (e_, cv) if err is None else (err + e_, cov + cv)
                n += 1
    v, s = err / n, cov / n
    sc, vc = s.sum(1), v.sum(1)
    gate, S, V = torch.zeros_like(sc), 0.0, 0.0
    for c in torch.argsort(-(sc / vc.clamp(min=1e-12))).tolist():
        si, vi = float(sc[c]), float(vc[c])
        if si <= 0 or (V > 0 and 2 * S * si * V + si * si * V <= S * S * vi):
            break
        gate[c], S, V = 1.0, S + si, V + vi
    weights = {"all": torch.ones_like(v), "snr_gate": (gate > 0).float()[:, None].expand_as(v)}

    # 2. the action pool: logged actions of the --pool runs (no thoughts), as the model sees them
    pool = []
    for run in a.pool:
        for r in read_rows(run / "actor.jsonl", run / "replay"):
            if r.get("parsed") and not r.get("think_text"):
                pool.append(assistant_content(r))
    pool = list(dict.fromkeys(pool))
    canon = actions()
    head = {"checkpoint": str(a.checkpoint) if a.checkpoint else "base", "calib_turns": n,
            "cells_snr_gate": int(gate.sum()), "pool_actions": len(pool)}
    print(json.dumps(head), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(head) + "\n")

    # 3. the bank: random simulated states, --visits-per-state actions each (80% pool, 20% canonical)
    bank = []  # (state index, action text, delta, action vec, action reading)
    states = []
    with torch.no_grad():
        for si in range(a.bank_states):
            sim = sim_at(a.death, rng.random(), rng.random(), rng.choice([None, 0, 1]))
            img = Image.fromarray(sim.frame)
            states.append((sim, state_reading(img), thumb(sim.frame)))
            for _ in range(a.visits_per_state):
                t = rng.choice(pool) if rng.random() < 0.8 else rng.choice(canon)
                s_ = play(sim, t)
                nimg = world if s_.done else Image.fromarray(s_.frame)
                bank.append((si, t, thumb(np.asarray(nimg)) - states[si][2], action_vec(t), action_reading(img, t),
                             state_reading(nimg)[a.id_layer]))
            if si % 50 == 0:
                print(f"bank {si}/{a.bank_states}", file=sys.stderr, flush=True)
    B_si = np.array([b[0] for b in bank])
    B_d = np.stack([b[2] for b in bank])
    B_av = np.stack([b[3] for b in bank])
    B_ar = np.stack([b[4] for b in bank])
    B_ar = B_ar / np.linalg.norm(B_ar, axis=1, keepdims=True)
    sub = B_d[rng.sample(range(len(B_d)), min(500, len(B_d)))]
    sq = (sub * sub).sum(1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * sub @ sub.T, 0.0))
    bw = float(np.median(dist[dist > 1e-6])) if (dist > 1e-6).any() else 1.0

    def nn_scale(X, cos=False):
        """Median distance to the nearest other bank action: the action kernel's bandwidth."""
        idx = rng.sample(range(len(X)), min(600, len(X)))
        Y = X[idx]
        D = (1 - Y @ X.T) if cos else np.sqrt(np.maximum((Y * Y).sum(1)[:, None] + (X * X).sum(1)[None] - 2 * Y @ X.T, 0))
        D[np.arange(len(idx)), idx] = np.inf
        m = D.min(1)
        return float(np.median(m[m > 1e-9])) if (m > 1e-9).any() else 1e-3

    h_vec, h_read = nn_scale(B_av), nn_scale(B_ar, cos=True)

    # 4. inverse dynamics on the --id-layer reading: phi(s) (64) -> MLP(phi(s), phi(s')) -> action vector
    Xs = torch.tensor(np.stack([states[b[0]][1][a.id_layer] for b in bank]), device=a.device)
    Xn = torch.tensor(np.stack([b[5] for b in bank]), device=a.device)
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    Y = torch.tensor(B_av, device=a.device)
    phi = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 64), torch.nn.GELU()).to(a.device)
    headn = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, Y.shape[1])).to(a.device)
    opt = torch.optim.Adam(list(phi.parameters()) + list(headn.parameters()), lr=1e-3)
    for step in range(2000):
        j = torch.randint(0, len(Xs), (256,), device=a.device)
        out = headn(torch.cat([phi((Xs[j] - mu) / sd), phi((Xn[j] - mu) / sd)], 1))
        loss = torch.nn.functional.mse_loss(out[:, :3], Y[j, :3]) + \
            torch.nn.functional.binary_cross_entropy_with_logits(out[:, 3:], Y[j, 3:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        id_loss = float(loss)
    phi_of = lambda x: phi((torch.tensor(x, device=a.device) - mu) / sd).detach().cpu().numpy()  # noqa: E731

    readers = {f"L{L}": (lambda st, L=L: st[1][L]) for L in layers}
    readers["pixels"] = lambda st: st[2]
    readers["invdyn"] = lambda st: phi_of(st[1][a.id_layer])
    R = {name: np.stack([f(st) for st in states]) for name, f in readers.items()}

    def hist_rewards(name, test_read, deltas, avs, ars):
        X = R[name]
        m = X.mean(0)
        Xc, q = X - m, test_read - m
        sim_ = (Xc @ q) / (np.linalg.norm(Xc, axis=1) * np.linalg.norm(q) + 1e-8)
        order = np.argsort(-sim_[B_si], kind="stable")[:a.k]
        D = B_d[order]
        out = {"vec": np.zeros(len(deltas)), "read": np.zeros(len(deltas))}
        missing = {"vec": 0, "read": 0}
        for j, d in enumerate(deltas):
            K = np.exp(-np.sum((D - d) ** 2, axis=1) / (2 * bw * bw)) + 1e-12
            den = float(K.mean())
            for kind, w in (("vec", np.exp(-np.sum((B_av[order] - avs[j]) ** 2, axis=1) / (2 * h_vec * h_vec))),
                            ("read", np.exp(-(1 - B_ar[order] @ ars[j]) / h_read))):
                if w.sum() < 1e-3:
                    missing[kind] += 1
                    continue
                out[kind][j] = math.log(float((w * K).sum() / w.sum())) - math.log(den)
        return out, missing

    # 5. test states
    results = {}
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
            idle = "<|action_start|>0 0 0 ;   ;   ;   ;   ;   ;  <|action_end|>"
            hist = [(now, idle)] * (a.window - 1)
            preds, logp, ars = [], [], []
            for t in acts:
                inp = render(hist + [(now, t)], tail=True)
                ids = inp["input_ids"][0].tolist()
                st, en = action_span(ids)
                o = model(**inp, output_hidden_states=True, logits_to_keep=len(ids) - st)
                sa, sb = query.slot_runs(ids)[-1]
                preds.append(column(o.hidden_states, sa, sb))
                ars.append(o.hidden_states[a.action_layer][0, st:en + 1].mean(0).float().cpu().numpy())
                lg = torch.log_softmax(o.logits[0].float(), -1)
                logp.append(float(sum(lg[i - st - 1, ids[i]] for i in range(st + 1, en + 1))))
            ars = np.stack(ars)
            ars = ars / np.linalg.norm(ars, axis=1, keepdims=True)
            avs = np.stack([action_vec(t) for t in acts])
            P = torch.stack(preds)
            T = torch.stack([target(im) for im in nexts])
            row = {"state": name, "A": len(acts), "e": int(eff.sum()), "right": int(right.sum()),
                   "e_sampled": int(eff[len(canon):].sum()), "right_sampled": int(right[len(canon):].sum())}

            def put(key, r):
                row[key] = {**gain(r, eff), "right_gain": right_gain(r, right)}

            for wname, w in weights.items():
                wv = (w / v.clamp(min=1e-12))[None]
                ll = -0.5 * (T.pow(2) * wv).sum((1, 2))[:, None] + torch.einsum("acd,bcd->ab", T, wv * P) \
                     - 0.5 * (wv * P.pow(2)).sum((1, 2))[None]
                put(f"tether_{wname}", (ll.diagonal() - (torch.logsumexp(ll, 1) - math.log(len(acts)))).cpu().numpy())
            reading = state_reading(now)
            test_read = {f"L{L}": reading[L] for L in layers}
            test_read["pixels"] = thumb(sim.frame)
            test_read["invdyn"] = phi_of(reading[a.id_layer])
            deltas = [thumb(np.asarray(im)) - thumb(sim.frame) for im in nexts]
            for rname in R:
                out, miss = hist_rewards(rname, test_read[rname], deltas, avs, ars)
                for kind in ("vec", "read"):
                    put(f"hist_{rname}_{kind}", out[kind])
                    row[f"hist_{rname}_{kind}"]["no_similar_action"] = miss[kind]
            put("policy", np.array(logp))
            results[name] = row
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")

    est = [k for k in results["start"] if k.startswith(("tether_", "hist_")) or k == "policy"]
    for path, steps in PATHS.items():
        trap = {"path": path, "steps": steps}
        for k in est:
            for metric in ("g", "right_gain"):
                gs = [results[s_][k][metric] for s_ in steps]
                trap[f"{k}:{metric}"] = round(math.prod(gs), 4) if all(g is not None for g in gs) else None
        print(json.dumps(trap), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(trap) + "\n")
    tail = {"id_loss": round(id_loss, 4), "h_vec": round(h_vec, 4), "h_read": round(h_read, 4), "bw": round(bw, 4),
            "bank_visits": len(bank)}
    print(json.dumps(tail), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(tail) + "\n")


if __name__ == "__main__":
    main()
