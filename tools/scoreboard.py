"""The standard table: diversity, prediction, coverage, generalization, per run.

    python tools/scoreboard.py [--runs-dir ~/runs] [RUN ...]     (default: every run with a coverage or probe row)

Columns:
  effective scenes   DIVERSITY: exp(entropy of time per scene), from tools/probes/coverage_probe.py
                     (computed here on the CPU and cached in RUNS/diversity_cache.json when the
                     probe has not run yet)
  skill own          PREDICTION on the run's own scenes: 1 - column error / copy error,
                     pooled over one event per scene (coverage_probe); > 0 = better than copy
  coverage           max(PREDICTION, 0) x DIVERSITY: scenes count only where the predictor beats
                     copy (otherwise more scenes would make a bad predictor score worse)
  held-out all/top   GENERALIZATION: skill on another run's play (world_model_probe --tokens on
                     the curio replay): 1 - column/copy over all patches, and on the 10 % most changed
  deep chg c2-4      change / power of the chunk 2-4 inputs on that replay (base ~0.33/0.41/0.43;
                     low = the deeper layers stopped carrying the frame)
  energy first->last the ENERGY OBJECTIVE (what a critic should improve): the trainer's per-turn
                     drive, first fifth -> last fifth of the run; "share" (old bucket reward) and
                     "setpoint" (distance) have different units
  scroll, mouse      behaviour, last 30 min: share of actions that scroll, median |mouse| (px)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import sys
from pathlib import Path


def last_row(path: Path, key: str | None = None) -> dict | None:
    """Last JSON row of a file (optionally the last whose checkpoint is not 'base')."""
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip().startswith("{")]
    if key:
        rows = [r for r in rows if r.get(key) != "base"]
    return rows[-1] if rows else None


def diversity(run_dir: Path, cache: dict, radius: float = 12.0) -> float | None:
    if run_dir.name in cache:
        return cache[run_dir.name]
    frames = sorted((run_dir / "replay").glob("0*.jpg"))
    if not frames:
        return None
    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parent / "probes"))
    from coverage_probe import scenes

    small = np.stack([np.asarray(Image.open(f).convert("L").resize((16, 9)), dtype=np.float32).ravel()
                      for f in frames])
    c = np.bincount(scenes(small, radius))
    p = c / c.sum()
    cache[run_dir.name] = round(float(math.exp(-(p * np.log(p)).sum())), 1)
    return cache[run_dir.name]


def behaviour(run_dir: Path, minutes: float = 30) -> tuple[float | None, float | None]:
    f = run_dir / "actor.jsonl"
    if not f.exists():
        return None, None
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not rows:
        return None, None
    end = rows[-1]["t"]
    seg = [r for r in rows if r["t"] >= end - minutes * 60]
    scroll, mouse = [], []
    for r in seg:
        head = r.get("text", "")[16:].split(";")[0].split()
        try:
            x, y, z = (int(v) for v in head[:3])
        except ValueError:
            continue
        scroll.append(z != 0)
        mouse.append(abs(x) + abs(y))
    if not scroll:
        return None, None
    return round(sum(scroll) / len(scroll), 2), round(st.median(mouse), 0)


def energy_trend(run_dir: Path) -> str | None:
    """The energy objective over the run: the trainer's per-turn drive (share of neurons energy
    forced or shut off, or the mean setpoint distance with --energy-reward setpoint), averaged per
    window, first fifth -> last fifth. The two modes have different units; the mode is printed."""
    f = run_dir / "trainer.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    d = [sum(r["drive"]) / len(r["drive"]) for r in rows if not r.get("warm") and r.get("drive")]
    if len(d) < 10:
        return None
    q = len(d) // 5
    out = (run_dir / "trainer.out").read_text(errors="replace") if (run_dir / "trainer.out").exists() else ""
    mode = "setpoint" if "energy-reward setpoint" in out else "share"
    return f"{mode} {st.mean(d[:q]):.3g}\u2192{st.mean(d[-q:]):.3g}"


def fmt(v, nd=2):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run names (t_X or X); default: every run with results")
    ap.add_argument("--runs-dir", type=Path, default=Path(os.path.expanduser("~/runs")))
    a = ap.parse_args()
    R = a.runs_dir
    cov = {}
    if (R / "coverage.jsonl").exists():
        for l in (R / "coverage.jsonl").read_text().splitlines():
            if l.strip().startswith("{"):
                r = json.loads(l)
                cov[r["run"]] = r
    names = [n if n.startswith("t_") else "t_" + n for n in a.runs] or sorted(
        set(cov) | {"t_" + p.stem.split("wm_tokens_", 1)[1] for p in R.glob("wm_tokens_*.jsonl")})
    cache_path = R / "diversity_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    print("Column titles: \u25b2 means higher is better, \u25bc means lower is better, "
          "~ means an important signal that does not rank runs by itself.\n")
    print("| run | effective scenes (diversity) ~ | skill own (prediction) \u25b2 | coverage \u25b2 | "
          "held-out all \u25b2 | held-out top \u25b2 | deep chg c2-4 \u25b2 | energy first\u2192last \u25bc | scroll ~ | mouse ~ |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name in names:
        run_dir = R / name
        if not run_dir.exists():
            continue
        c = cov.get(name, {})
        div = c.get("effective_scenes") or diversity(run_dir, cache)
        probe = last_row(R / f"wm_tokens_{name[2:]}.jsonl", key="checkpoint")
        ho_all = ho_top = deep = None
        if probe and "all" in probe and "col" in probe["all"]:
            p = probe["all"]
            ho_all = round(1 - p["col"][0], 3)
            ho_top = round(1 - p["top_col"][0] / p["top_copy"][0], 3)
            if "raw_copy" in p:
                deep = "/".join(f"{c_ / w:.2f}" for c_, w in zip(p["raw_copy"][1:4], p["raw_power"][1:4]))
        sc, mo = behaviour(run_dir)
        # coverage counts scenes only where the predictor beats copy: a worse-than-copy predictor scores 0,
        # not "more negative the more scenes it saw"; its skill shows in the skill column
        skill_own = c.get("skill_vs_copy")
        coverage = round(max(skill_own, 0.0) * div, 2) if skill_own is not None and div is not None else None
        print(f"| {name[2:]} | {fmt(div, 1)} | {fmt(skill_own, 3)} | {fmt(coverage, 2)} | "
              f"{fmt(ho_all, 3)} | {fmt(ho_top, 3)} | {deep or '—'} | {energy_trend(run_dir) or '—'} | {fmt(sc)} | {fmt(mo, 0)} |")
    cache_path.write_text(json.dumps(cache, indent=1))


if __name__ == "__main__":
    main()
