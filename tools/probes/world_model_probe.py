"""World-model probe: how well the trained state predicts the next frame's input
(evaluation only; same frames and targets for every checkpoint).

    python tools/probes/world_model_probe.py --ref RUN --first 3000 --out probe.jsonl \
        base RUN_A/checkpoints/step_000689.pt RUN_B/checkpoints/...

Frames and actions come from one reference run (RUN/actor.jsonl, RUN/replay),
so a policy that paused its own game is scored on the same world as the rest.
Per decision t, in consecutive windows of --window decisions:
- x_t: the checkpoint's centre state (layers[12]) at the last action token of turn t;
- y_t: the untouched model's mean image-token input embedding of frame t (the
  target is fixed across checkpoints).
Ridge from x_t to y_{t+1}, fit on the first 70 % of pairs (alpha picked on the
last part of that), scored on the last 30 %: R^2 on per-dimension
standardized targets, averaged over dimensions. Baselines: copy (y_t as the
prediction of y_{t+1}) and ridge from y_t. "gain" = R^2(state) - R^2(ridge y_t):
what the state knows about the next frame beyond the current one.

--events N (graded version, scores the depth columns): N sparse events from
the whole reference run, each L consecutive decisions plus the next one (L
cycles through --lengths, all short). An event's target is the transition
from its last decision to the next frame, binned by how much that frame
changes (64x36 gray L1): "jump" (top 15 %, half the events), "middle", and
"similar" (bottom 30 %, a quarter each). Events at least 8 decisions apart.
Per chunk of --chunk layers (as the chunk tether), the column value is, per
dimension, the average of the chunk's layer outputs at the last action token
of turn t; its target is the chunk's input averaged over frame t+1's image
tokens. No readout is fitted: columns and targets are standardized per
dimension by the early events' statistics (first 70 % of the run), and the
later events' target pairs are scored as R^2 of the standardized column
against the standardized target, per chunk, per bin and per length.
Baseline: the chunk's input at frame t (copy). "gain" = R^2(columns) -
R^2(copy). A curiosity system that trains the next-input prediction should
raise the gain most in the jump bin.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import CENTRE, assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.actor_objective import image_means, image_runs, turn_positions  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def ridge_r2(xtr, ytr, xte, yte, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0)) -> float:
    """Mean per-dimension R^2 of ridge x -> y on the test split (both standardized by train stats)."""
    def z(a, ref):
        return (a - ref.mean(0)) / (ref.std(0) + 1e-6)
    xte, yte = z(xte, xtr), z(yte, ytr)
    xtr, ytr = z(xtr, xtr), z(ytr, ytr)
    n = xtr.shape[0]
    cut = int(0.8 * n)

    def fit(x, y, alpha):
        d = x.shape[1]
        return torch.linalg.solve(x.T @ x + alpha * torch.eye(d, dtype=x.dtype), x.T @ y)

    def r2(w, x, y):
        return float(1 - ((x @ w - y) ** 2).mean(0).div(y.var(0) + 1e-9).mean())

    best = max(alphas, key=lambda al: r2(fit(xtr[:cut], ytr[:cut], al), xtr[cut:], ytr[cut:]))
    return r2(fit(xtr, ytr, best), xte, yte)


def frame_changes(ref: Path, rows) -> dict:
    """index i -> 64x36 gray L1 change from decision i's frame to i+1's (consecutive decisions only)."""
    import numpy as np

    small = {}

    def g(i):
        if i not in small:
            small[i] = np.asarray(Image.open(ref / "replay" / f"{rows[i]['n']:06d}.jpg").convert("L").resize((64, 36)),
                                  dtype=np.float32)
        return small[i]

    out = {}
    for i in range(len(rows) - 1):
        if rows[i + 1]["n"] == rows[i]["n"] + 1:
            out[i] = float(np.abs(g(i) - g(i + 1)).mean())
            small.pop(i, None)
    return out


def pick_events(rows, change: dict, n_events: int, lengths: list[int], seed: int, gap: int = 8):
    """[(start, end, length, bin, change)]: rows[start..end] consecutive, the target is end-1 -> end."""
    import random

    vals = sorted(change.values())
    lo, hi = vals[int(0.30 * len(vals))], vals[int(0.85 * len(vals))]
    rng = random.Random(seed)
    bins = {"jump": [], "middle": [], "similar": []}
    for e, d in change.items():
        bins["jump" if d >= hi else "similar" if d <= lo else "middle"].append(e)
    want = {"jump": n_events // 2, "middle": n_events // 4, "similar": n_events - n_events // 2 - n_events // 4}
    taken, events, k = [], [], 0
    for b in ("jump", "middle", "similar"):
        cand = bins[b][:]
        rng.shuffle(cand)
        got = 0
        for e in cand:
            if got >= want[b]:
                break
            L = lengths[k % len(lengths)]
            s0 = e - L + 1
            if s0 < 0 or any(rows[j + 1]["n"] != rows[j]["n"] + 1 for j in range(s0, e + 1)):
                continue
            if any(abs(e - t) < gap + L for t in taken):
                continue
            taken.append(e)
            events.append((s0, e + 1, L, b, change[e]))
            got += 1
            k += 1
    return sorted(events), {"lo": round(lo, 2), "hi": round(hi, 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="'base' or paths to trainer checkpoints (step_*.pt)")
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--first", type=int, default=3000, help="use the reference run's first N decisions")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--events", type=int, default=0, help="graded version: N sparse events over the whole run")
    ap.add_argument("--lengths", default="2,4,6", help="decisions of context per event (--events)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", type=Path, default=None,
                    help="(--events) write one line per test event: frame change, bin, length, and per chunk the "
                         "squared error of the standardized columns and of copy, for gain-vs-change curves")
    ap.add_argument("--tokens", action="store_true",
                    help="(--events) score the per-patch (1x1 x depth) columns as the --tether tokens trainer "
                         "does: at each image token, the chunk's average output on frame t against the chunk's "
                         "input on frame t+1, raw, relative to copy; all patches and the 10%% most changed")
    ap.add_argument("--chunk", type=int, default=4, help="layers per depth column chunk (--events), as --tether-chunk")
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    rows = read_rows(a.ref / "actor.jsonl", a.ref / "replay")
    if a.events:
        change = frame_changes(a.ref, rows)
        events, thresholds = pick_events(rows, change, a.events, [int(x) for x in a.lengths.split(",")], a.seed)
        windows = [rows[s0:e + 1] for s0, e, *_ in events]
        split_n = rows[int(0.7 * len(rows))]["n"]
        print(json.dumps({"events": len(events), "bins": {b: sum(ev[3] == b for ev in events) for b in
                          ("jump", "middle", "similar")}, "change_thresholds": thresholds}), flush=True)
    else:
        rows = rows[:a.first]
        windows = [rows[i:i + a.window] for i in range(0, len(rows) - a.window + 1, a.window)]

    def inputs(win):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for r in win:
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT}, {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    targets: list[torch.Tensor] | None = None
    for ck in ["base"] + [c for c in a.checkpoints if c != "base"]:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
        if ck != "base":
            sd = torch.load(ck, map_location="cpu")
            missing = [k for k in sd if k not in dict(model.named_parameters())]
            model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        else:
            missing = []
        image_token = model.config.image_token_id
        xs, ys = [], []
        with torch.no_grad():
            for win in windows:
                inp = inputs(win)
                ids = inp["input_ids"][0].tolist()
                turns = turn_positions(ids, tok, prefill="<|action_start|")
                if len(turns) != len(win):
                    xs.append(None)
                    ys.append(None)
                    continue
                hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
                after = [t["action"][-1] for t in turns]
                states = [t["state"] for t in turns]
                if a.events and a.tokens:
                    xs.append(token_scores(hs, image_runs(ids, image_token, states), a.chunk))
                    ys.append(None)
                    continue
                if a.events:
                    nl = len(hs) - 1
                    # per chunk: (T, d) column values (average of the chunk's layer outputs after acting)
                    # and (T, d) the chunk's input over each turn's image tokens
                    xs.append(torch.stack([torch.stack([hs[lo + k + 1][0, after] for k in range(a.chunk)]).mean(0)
                                           for lo in range(0, nl, a.chunk)]).float().cpu())
                    ys.append(torch.stack([image_means(ids, hs[lo][0], image_token, states)
                                           for lo in range(0, nl, a.chunk)]).float().cpu())
                    continue
                xs.append(hs[CENTRE][0, after].float().cpu())
                ys.append(image_means(ids, hs[0][0], image_token, states).float().cpu())
        if a.events and a.tokens:
            row = token_summary(ck, events, xs)
            row["unmatched_keys"] = len(missing)
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            del model
            torch.cuda.empty_cache()
            continue
        if a.events:  # targets are this checkpoint's own chunk inputs, as in training
            row = graded(ck, events, windows, xs, ys, split_n, a.dump)
            row["unmatched_keys"] = len(missing)
            print(json.dumps(row), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            del model
            torch.cuda.empty_cache()
            continue
        if targets is None:
            targets = ys  # the untouched model's inputs: the same target for every checkpoint
        X = torch.cat([x[:-1] for x, y in zip(xs, targets) if x is not None and y is not None]).double()
        Y = torch.cat([y[1:] for x, y in zip(xs, targets) if x is not None and y is not None]).double()
        Yc = torch.cat([y[:-1] for x, y in zip(xs, targets) if x is not None and y is not None]).double()
        n = X.shape[0]
        cut = int(0.7 * n)
        r2_state = ridge_r2(X[:cut], Y[:cut], X[cut:], Y[cut:])
        r2_cur = ridge_r2(Yc[:cut], Y[:cut], Yc[cut:], Y[cut:])
        yz = (Y[cut:] - Y[:cut].mean(0)) / (Y[:cut].std(0) + 1e-6)
        cz = (Yc[cut:] - Y[:cut].mean(0)) / (Y[:cut].std(0) + 1e-6)
        r2_copy = float(1 - ((cz - yz) ** 2).mean(0).div(yz.var(0) + 1e-9).mean())
        row = {"checkpoint": ck, "pairs": n, "test_pairs": n - cut, "r2_state": round(r2_state, 4),
               "r2_ridge_current_frame": round(r2_cur, 4), "r2_copy": round(r2_copy, 4),
               "gain": round(r2_state - r2_cur, 4), "unmatched_keys": len(missing)}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        del model
        torch.cuda.empty_cache()


def token_scores(hs, runs, chunk: int, top: float = 0.1):
    """Per chunk, for the event's last transition (frame t = runs[-2], t+1 = runs[-1]): the
    per-patch columns' error relative to copy, over all patches and the most-changed ones.
    None if the two frames have different token counts."""
    (a1, b1), (a2, b2) = runs[-2], runs[-1]
    if b1 - a1 != b2 - a2:
        return None
    out = []
    for lo in range(0, len(hs) - 1, chunk):
        x = torch.stack([hs[lo + k + 1][0, a1:b1] for k in range(chunk)]).mean(0).float()
        y, c = hs[lo][0, a2:b2].float(), hs[lo][0, a1:b1].float()
        se, ce = (x - y).pow(2).mean(1), (c - y).pow(2).mean(1)
        ref = float(ce.mean()) + 1e-12
        k = max(1, int(top * ce.numel()))
        idx = ce.topk(k).indices
        out.append((float(se.mean()) / ref, float(se[idx].mean()) / ref, float(ce[idx].mean()) / ref, ref,
                    float(y.pow(2).mean())))
    return out


def token_summary(ck, events, xs) -> dict:
    """Medians over events of the copy-relative errors (copy = 1.0 over all patches), per chunk,
    overall and per frame-change bin."""
    import statistics as st

    def summ(sel):
        sel = [x for x in sel if x is not None]
        if len(sel) < 3:
            return {"n": len(sel)}
        n_ch = len(sel[0])
        med = lambda i, c: round(st.median(x[c][i] for x in sel), 3)  # noqa: E731
        return {"n": len(sel), "col": [med(0, c) for c in range(n_ch)],
                "top_col": [med(1, c) for c in range(n_ch)], "top_copy": [med(2, c) for c in range(n_ch)],
                # raw copy error (frame-to-frame change of the chunk input) and the input's mean square:
                # their ratio shows whether the chunk's input still changes with the frame
                "raw_copy": [float(f"{st.median(x[c][3] for x in sel):.4g}") for c in range(n_ch)],
                "raw_power": [float(f"{st.median(x[c][4] for x in sel):.4g}") for c in range(n_ch)]}

    return {"checkpoint": ck, "tokens": True, "all": summ(xs),
            "by_bin": {b: summ([x for ev, x in zip(events, xs) if ev[3] == b]) for b in ("jump", "middle", "similar")}}


def graded(ck, events, windows, xs, ys, split_n, dump=None) -> dict:
    """Score the depth columns on the later events' target pairs, per chunk, bin and length.
    xs/ys per event: (chunks, T, d) column values and chunk inputs."""
    tr_x, tr_y, test = [], [], []
    for (s0, e, L, b, d), win, x, y in zip(events, windows, xs, ys):
        if x is None or y is None:
            continue
        if win[-1]["n"] < split_n:
            tr_x.append(x[:, :-1]), tr_y.append(y[:, 1:])
        elif win[0]["n"] >= split_n:
            test.append((b, L, x[:, -2], y[:, -1], y[:, -2], d))
    TX, TY = torch.cat(tr_x, 1).double(), torch.cat(tr_y, 1).double()  # (chunks, pairs, d)
    mx, sx = TX.mean(1), TX.std(1) + 1e-6
    my, sy = TY.mean(1), TY.std(1) + 1e-6

    def r2(pred, yz):
        return float(1 - ((pred - yz) ** 2).mean(0).div(yz.var(0) + 1e-9).mean())

    def score(sel):
        if len(sel) < 5:
            return {"n": len(sel)}
        X = torch.stack([t[2] for t in sel], 1).double()
        Y = torch.stack([t[3] for t in sel], 1).double()
        C = torch.stack([t[4] for t in sel], 1).double()
        out = {"n": len(sel), "r2_columns": [], "r2_copy": [], "gain": []}
        for c in range(X.shape[0]):
            xz, yz, cz = (X[c] - mx[c]) / sx[c], (Y[c] - my[c]) / sy[c], (C[c] - my[c]) / sy[c]
            rc, rp = r2(xz, yz), r2(cz, yz)
            out["r2_columns"].append(round(rc, 3)), out["r2_copy"].append(round(rp, 3)), out["gain"].append(round(rc - rp, 3))
        return out

    if dump is not None:
        with open(dump, "a") as fh:
            for b, L, x, y, c, d in test:
                xz, yz, cz = (x.double() - mx) / sx, (y.double() - my) / sy, (c.double() - my) / sy
                fh.write(json.dumps({"checkpoint": ck, "change": round(d, 3), "bin": b, "length": L,
                                     "se_columns": [round(float(v), 4) for v in (xz - yz).pow(2).mean(1)],
                                     "se_copy": [round(float(v), 4) for v in (cz - yz).pow(2).mean(1)]}) + "\n")
    lengths = sorted({t[1] for t in test})
    return {"checkpoint": ck, "graded": True, "chunks": int(TX.shape[0]), "train_pairs": int(TX.shape[1]),
            "test_events": len(test), "all": score(test),
            "by_bin": {b: score([t for t in test if t[0] == b]) for b in ("jump", "middle", "similar")},
            "by_length": {str(L): score([t for t in test if t[1] == L]) for L in lengths}}


if __name__ == "__main__":
    main()
