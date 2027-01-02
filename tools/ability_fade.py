"""Ability fade: the share of each Craftax-Classic action family in the first and the last tenth of a run (user,
2026-12-26: C-TeC as published stops using DO late in training while its "ever" scores, which only rise, hide
it). A family whose share falls toward 0 is an ability the policy is losing; uniform random gives each action
1/17 (DO 0.059).

    python tools/ability_fade.py RUN_DIR [RUN_DIR ...] [--by-arm] [--frac 0.1]

RUN_DIR holds log.jsonl from examples/craftax_ctec.py (rows with "actions": that update's action counts).
--by-arm groups NAME_sS runs by NAME and prints the mean over seeds.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

FAMILIES = {"noop": [0], "move": [1, 2, 3, 4], "do": [5], "sleep": [6], "place": [7, 8, 9, 10],
            "make": [11, 12, 13, 14, 15, 16]}


def fade(run: Path, frac: float = 0.1) -> dict | None:
    rows = [json.loads(l) for l in (run / "log.jsonl").open() if '"actions"' in l]
    hist = [r["actions"] for r in rows if isinstance(r.get("actions"), list)]
    if len(hist) < 2:
        return None
    k = max(1, int(len(hist) * frac))
    out = {}
    for part, name in ((hist[:k], "first"), (hist[-k:], "last")):
        s = np.asarray(part, float).sum(0)
        out[name] = {f: float(s[ix].sum() / s.sum()) for f, ix in FAMILIES.items()}
    out["updates"] = len(hist)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--by-arm", action="store_true")
    ap.add_argument("--frac", type=float, default=0.1)
    a = ap.parse_args()
    res = {r.name: fade(r, a.frac) for r in a.runs if (r / "log.jsonl").exists()}
    res = {k: v for k, v in res.items() if v}
    if a.by_arm:
        arms: dict[str, list] = {}
        for name, v in res.items():
            arms.setdefault(re.sub(r"_s\d+$", "", name), []).append(v)
        res = {arm: {p: {f: float(np.mean([v[p][f] for v in vs])) for f in FAMILIES} for p in ("first", "last")}
               | {"seeds": len(vs)} for arm, vs in arms.items()}
    for name, v in res.items():
        line = "  ".join(f"{f} {v['first'][f]:.3f}->{v['last'][f]:.3f}" for f in FAMILIES)
        print(f"{name}: {line}")


if __name__ == "__main__":
    main()
