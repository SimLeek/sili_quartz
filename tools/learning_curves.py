"""Learning speed and estimated plateau per run, so a fast learner that levels off low is not ranked above a slow
one still climbing (user, 2026-12-25: GRUs learn fast and plateau low, transformers learn slowly and plateau
later). For each run, a cumulative measure y(t) (map seen, achievements ever: both only rise) over steps per
world is fitted with

    y(t) = A - B exp(-t / tau)

(A the plateau, tau the time constant; for each tau on a log grid A and B are least squares, the best tau
kept). t90 = tau ln 10 is when 90% of the way from the start to A is covered. A run with t90 beyond its own
length is "still climbing": its A is an extrapolation (it can exceed what is possible, e.g. a map share > 1),
so a climbing run's plateau counts only as "at least its final value" and stays out of the arm's plateau
mean; plateaus of shares are capped at 1.

    python tools/learning_curves.py RUN_DIR [RUN_DIR ...] [--metric seen,achievements] [--by-arm]

RUN_DIR holds log.jsonl from examples/craftax_ctec.py (rows with "steps") or examples/craftax_agent.py (rows
with "decisions" and, every --report-every segments, "coverage"). --by-arm groups NAME_sS runs by NAME and
prints the mean and sd over seeds.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np


def curve(run: Path, metric: str) -> tuple[np.ndarray, np.ndarray]:
    ts, ys = [], []
    for line in (run / "log.jsonl").open():
        j = json.loads(line)
        cov = j.get("coverage")
        if not cov or metric not in cov:
            continue
        t = j.get("steps", j.get("decisions"))
        if t is None:
            continue
        if ts and t < ts[-1]:  # a requeued run restarted and appended: keep the last attempt
            ts, ys = [], []
        ts.append(float(t))
        ys.append(float(cov[metric]))
    return np.array(ts), np.array(ys)


def fit(t: np.ndarray, y: np.ndarray) -> dict:
    """y = A - B exp(-t / tau): the least-squares best over a log grid of tau."""
    if len(t) < 5:
        return {}
    span = t[-1]
    best = None
    for tau in np.geomspace(span / 200, span * 50, 400):
        e = np.exp(-t / tau)
        X = np.stack([np.ones_like(t), -e], 1)
        (A, B), *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ np.array([A, B]) - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, A, B, tau)
    sse, A, B, tau = best
    t90 = tau * math.log(10)
    return {"plateau": float(A), "t90": float(t90), "final": float(y[-1]), "length": float(span),
            "climbing": bool(t90 > span), "rmse": math.sqrt(sse / len(t))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--metric", default="seen,achievements")
    ap.add_argument("--by-arm", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="also write every run's fits here")
    a = ap.parse_args()
    metrics = a.metric.split(",")
    rows = {}
    for run in a.runs:
        if not (run / "log.jsonl").exists():
            continue
        rows[run.name] = {m: fit(*curve(run, m)) for m in metrics}
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    if not a.by_arm:
        for name, r in rows.items():
            print(name, " | ".join(f"{m}: final {f['final']:.3f} plateau {f['plateau']:.3f} t90 {f['t90']:.0f}"
                                   f"{' CLIMBING' if f['climbing'] else ''}" for m, f in r.items() if f))
        return
    arms: dict[str, list] = {}
    for name, r in rows.items():
        arm = re.sub(r"_s\d+$", "", name)
        arms.setdefault(arm, []).append(r)
    for arm, rs in arms.items():
        out = []
        for m in metrics:
            fs = [r[m] for r in rs if r.get(m)]
            if not fs:
                continue
            t9, fi = (np.array([f[k] for f in fs]) for k in ("t90", "final"))
            settled = [min(f["plateau"], 1.0) for f in fs if not f["climbing"]]
            climb = [f["final"] for f in fs if f["climbing"]]
            pl = (f"plateau {np.mean(settled):.3f}±{np.std(settled):.3f}" if settled else "plateau -")
            if climb:
                pl += f", {len(climb)}/{len(fs)} still climbing (>= {min(climb):.3f})"
            out.append(f"{m}: final {fi.mean():.3f}±{fi.std():.3f} {pl} t90 median {np.median(t9):.0f}")
        print(f"{arm} (n={len(rs)}): " + " | ".join(out))


if __name__ == "__main__":
    main()
