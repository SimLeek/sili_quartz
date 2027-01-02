"""Every table of the Craftax ablation report (docs/results/2026-12-25-craftax-ablations.md) from the finished
runs, as one markdown file: coverage and entropy (mean and sd over seeds, then per seed), the ability fade, p(DO)
read off the networks, and the trap tests. Numbers only. CPU only; the queue runs it after the whole batch.

    python tools/craftax_report_tables.py --root ~/results_data/craftax --out ~/results_data/craftax/report

Arms and folders: tools/craftax_trap_tests.py's runs(). full_lecun (the code before 8c3e278) is left out:
agent_lecun is the full agent with LeCun init, given over all its seeds and over seeds 0-2 (the seeds of the
one-change arms). Runs without coverage.json are listed as missing. Exits 1 if an agent run was made by the old
code (no log_ratio_max in its log) or a run is missing, after writing the tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ability_fade import FAMILIES, fade  # noqa: E402
from craftax_trap_tests import runs  # noqa: E402

PCT = ("seen", "walked", "actions", "achievements", "per_life")


def read_run(d: Path, script: str) -> dict | None:
    if not (d / "coverage.json").exists():
        return None
    r = dict(json.loads((d / "coverage.json").read_text())["mean"])
    rows = [json.loads(ln) for ln in (d / "log.jsonl").open()]
    ent = [x["entropy"] for x in rows if isinstance(x.get("entropy"), (int, float))]
    r["entropy"] = float(np.mean(ent[-max(1, len(ent) // 4):])) if ent else float("nan")
    r["fade"] = fade(d)
    if script == "agent":
        ratio = [x["log_ratio_max"] for x in rows if x.get("log_ratio_max") is not None]
        r["old_code"] = not ratio
        r["ratio"] = max(ratio, default=float("nan"))
        r["skipped"] = sum(bool(x.get("dec_step_skipped")) for x in rows)
    return r


def ms(vals, scale: float = 1.0, nd: int = 1) -> str:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float) * scale
    if not len(v):
        return "-"
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("~/results_data/craftax"))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    root, out = a.root.expanduser(), a.out.expanduser()
    arms: dict[str, dict[int, dict]] = {}
    script_of, missing, old = {}, [], []
    for name, seed, script, _, d, _ in runs(root):
        if name == "full_lecun":
            continue
        r = read_run(d, script)
        if r is None:
            missing.append(f"{name} s{seed} ({d})")
            continue
        script_of[name] = script
        arms.setdefault(name, {})[seed] = r
        if r.get("old_code"):
            old.append(f"{name} s{seed}")
    groups = []
    for name, by in arms.items():
        groups.append((name, by))
        if name == "agent_lecun":
            groups.append((name + " (seeds 0-2)", {s: r for s, r in by.items() if s < 3}))

    txt = ["# Craftax report tables\n", f"Missing runs: {', '.join(missing) or 'none'}\n",
           f"Agent runs from the old code: {', '.join(old) or 'none'}\n", "## Mean ± sd over seeds\n"]
    txt.append(table(["arm", "seeds", *PCT, "deaths/world", "entropy, last 25%"],
                     [[n, str(len(by)), *(ms([r.get(k) for r in by.values()], 100) for k in PCT),
                       ms([r["deaths"] for r in by.values()], 1, 0), ms([r["entropy"] for r in by.values()], 1, 2)]
                      for n, by in groups]))
    txt.append("## Per seed\n")
    txt.append(table(["run", *PCT, "deaths/world", "entropy, last 25%", "largest log ratio", "skipped steps"],
                     [[f"{n} s{s}", *(ms([r.get(k)], 100) for k in PCT), ms([r["deaths"]], 1, 0),
                       ms([r["entropy"]], 1, 3), ms([r.get("ratio")], 1, 2), str(r.get("skipped", "-"))]
                      for n, by in arms.items() for s, r in sorted(by.items())]))
    txt.append("## Ability fade: share of each action family, first tenth → last tenth of the run\n")
    txt.append(table(["run", *FAMILIES],
                     [[f"{n} s{s}", *(f"{r['fade']['first'][f]:.3f} → {r['fade']['last'][f]:.3f}" for f in FAMILIES)]
                      for n, by in arms.items() for s, r in sorted(by.items()) if r["fade"]]))

    txt.append("## Largest p(DO) found on any scene facing a tree / grass, per seed (C-TeC runs)\n")
    rows = []
    for n, by in arms.items():
        cells = {"tree": [], "grass": []}
        for s in sorted(by):
            f = root / "docheck" / f"{n}_s{s}" / "do_check.json"
            t = (json.loads(f.read_text()).get("targets") if f.exists() else None) or {}
            for k, c in cells.items():
                c.append(f"{t[k]['p_best']:.2g}" if k in t else "-")
        if any(x != "-" for c in cells.values() for x in c):
            rows.append([n, *(" / ".join(c) for c in cells.values())])
    txt.append(table(["arm", "tree", "grass"], rows))

    txt.append("## Trap tests (fresh worlds, a chat trap about every 200 decisions)\n")
    rows, no_trap = [], []
    for n, by in groups:
        base = n.split(" ")[0]
        for mode in ("none",) if base == "uniform_policy" else ("frozen", "learning"):
            res = []
            for s in sorted(by):
                f = root / "traptest" / f"{base}_s{s}_{mode}" / "coverage.json"
                if f.exists():
                    res.append(json.loads(f.read_text())["mean"])
                elif n == base:
                    no_trap.append(f"{base} s{s} {mode}")
            if res:
                rows.append([n, mode, str(len(res)), ms([r.get("traps") for r in res]),
                             ms([r.get("trap_escaped") for r in res], 1, 3),
                             ms([r.get("trap_median_steps") for r in res], 1, 0),
                             *(ms([r.get(k) for r in res], 100) for k in ("seen", "achievements", "per_life"))])
    txt.append(table(["arm", "learning", "seeds", "traps/world", "trap_escaped", "trap_median_steps", "seen",
                      "achievements", "per_life"], rows))
    txt.append(f"No trap test: {', '.join(no_trap) or 'none'}\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text("\n".join(txt))
    (out / "runs.json").write_text(json.dumps(arms, indent=1))
    print(f"{out}/tables.md: {sum(map(len, arms.values()))} runs, {len(missing)} missing, {len(old)} on the old code")
    return 1 if missing or old else 0


if __name__ == "__main__":
    raise SystemExit(main())
