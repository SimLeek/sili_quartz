"""How much does the agent's chosen action change its next input? Measured on the screen, no model (CPU).

    python tools/probes/action_effect.py RUN [RUN ...] [--lag 1,2] [--window-s 300] [--out effect.jsonl]

Question (user, 2026-12-14): a stuck run keeps acting while nothing it does changes the screen (mouse in
the corner of the death screen, Esc on a screen Esc does not leave); exploring a menu changes it with
every click. Empowerment through the tether (empowerment_check.py) reads what the model PREDICTS its
actions do; this reads what they did.

Each decision n has the frame it saw (RUN/replay/n.jpg) and its action (actor.jsonl `text`: mouse
dx dy scroll, then six key steps). Its action can show in frame n + lag (lag 1: the next decision's
frame; lag 2: the actor is pipelined, --credit-lag 1). Change after n = mean |frame n+lag - frame
n+lag-1| on 80x45 grey thumbnails, in units of D: the median change between frames 60 s apart over the
first 15 min of all runs given (still.py's shared scale, so runs compare).

Classes per decision: idle (no keys, |dx| + |dy| < 3), mouse (|dx| + |dy| >= 20, no keys), keys (any
key). Matched context: within each --window-s window, effect = mean change after acting (mouse or
keys) - mean change after idle; a window without >= 5 of each is skipped. Prints per run, overall and
per third of the run: median effect over windows, share of windows scored, and the mean change after
each class. Near 0 with plenty of acting = the agent's actions do nothing it can see.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

KEY_STEPS = 6


def parse_action(text: str):
    """(|dx| + |dy|, n keys) from an action text, or None if it does not parse."""
    body = text.split("<|action_start|>")[-1].split("<|action_end|>")[0].lstrip(">")
    parts = body.split(";")
    head = parts[0].split()
    if len(head) < 2:
        return None
    try:
        dx, dy = float(head[0]), float(head[1])
    except ValueError:
        return None
    keys = sum(len(p.split()) for p in parts[1:1 + KEY_STEPS])
    return abs(dx) + abs(dy), keys


def kind(mouse: float, keys: int) -> str | None:
    if keys:
        return "keys"
    if mouse < 3:
        return "idle"
    if mouse >= 20:
        return "mouse"
    return None  # small mouse moves: neither


def load(run: Path):
    T, N, X, K = [], [], [], []
    with open(run / "actor.jsonl") as fh:
        for line in fh:
            if not line.startswith('{"t"'):
                continue
            r = json.loads(line)
            p = run / "replay" / f"{r['n']:06d}.jpg"
            if not p.exists():
                continue
            a = parse_action(r.get("text") or "") if r.get("parsed") else None
            T.append(r["t"])
            N.append(r["n"])
            K.append(kind(*a) if a else None)
            X.append(np.asarray(Image.open(p).convert("L").resize((80, 45)), dtype=np.float32))
    return np.array(T), np.array(N), np.stack(X), K


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--lag", default="1,2")
    ap.add_argument("--window-s", type=float, default=300.0)
    ap.add_argument("--min-each", type=int, default=5)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    lags = [int(x) for x in a.lag.split(",")]

    data = {}
    for run in a.runs:
        data[run] = load(run)
        print(f"loaded {run.name}: {len(data[run][0])} frames", file=sys.stderr, flush=True)
    early = []
    for T, _, X, _ in data.values():
        j = np.searchsorted(T, T + 60.0)
        ok = (j < len(T)) & (T < T[0] + 900)
        early.append(np.abs(X[ok] - X[j[ok]]).mean((1, 2)))
    D = float(np.median(np.concatenate(early)))
    print(json.dumps({"D": round(D, 2)}), flush=True)

    for run, (T, N, X, K) in data.items():
        consecutive = np.diff(N) == 1  # frame i+1 is the next decision's frame
        step = np.abs(np.diff(X, axis=0)).mean((1, 2)) / D  # change from frame i to i+1
        span = T[-1] - T[0]
        row = {"run": run.name, "decisions": len(T)}
        for lag in lags:
            # change after decision i: frame i+lag-1 -> i+lag
            n = len(T) - lag
            ch = step[lag - 1:lag - 1 + n]
            ok = np.array([all(consecutive[i:i + lag]) for i in range(n)])
            kinds = np.array([K[i] for i in range(n)], dtype=object)
            out = {}
            for part, (lo, hi) in {"all": (0, 1), "third1": (0, 1 / 3), "third2": (1 / 3, 2 / 3),
                                   "third3": (2 / 3, 1)}.items():
                t_lo, t_hi = T[0] + lo * span, T[0] + hi * span
                sel = ok & (T[:n] >= t_lo) & (T[:n] <= t_hi)
                effects, scored, windows = [], 0, 0
                w = t_lo
                while w < t_hi:
                    m = sel & (T[:n] >= w) & (T[:n] < w + a.window_s)
                    act = m & ((kinds == "mouse") | (kinds == "keys"))
                    idle = m & (kinds == "idle")
                    if m.any():
                        windows += 1
                    if act.sum() >= a.min_each and idle.sum() >= a.min_each:
                        effects.append(float(ch[act].mean() - ch[idle].mean()))
                        scored += 1
                    w += a.window_s
                means = {k: (round(float(ch[sel & (kinds == k)].mean()), 3) if (sel & (kinds == k)).any() else None)
                         for k in ("idle", "mouse", "keys")}
                shares = {k: round(float((sel & (kinds == k)).sum() / max(1, sel.sum())), 3)
                          for k in ("idle", "mouse", "keys")}
                out[part] = {"effect": round(float(np.median(effects)), 3) if effects else None,
                             "windows_scored": f"{scored}/{windows}", "change_after": means, "share": shares}
            row[f"lag{lag}"] = out
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
