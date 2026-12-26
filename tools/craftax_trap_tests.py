"""Submit a trap test for every run of the Craftax ablation matrices (tools/craftax_ablations.py): the run's
final.pt resumed in fresh worlds (seed + 100) with the chat trap (sili_quartz/worlds/trap.py) about every 200
decisions per world, about 20 traps a world (10,000 decisions), twice: frozen (every learning rate 0: what the
run learned) and learning (the run's own learning on; C-TeC's annealed lr starts again from 2e-4). The
uniform policy has one test (nothing to freeze). A test waits for its run (the queue's --after).

    python tools/craftax_trap_tests.py --code ~/sq_trap --out ~/results_data/craftax/traptest [--dry-run]

--kind do_check submits instead, per GRU-core C-TeC run, tools/craftax_do_check.py (can the run ever take DO
facing a tree or grass, i.e. ever fill the inventory bar: read off the network; CPU only).

Runs (Bee ~/results_data/craftax): the first matrix in abl/ (seeds 0-2; seed 0 of four arms in v2_*; some data
folders keep the arms' names from before the 2026-12-25 rename), the plus matrix in plus/ (seeds 0-4).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from craftax_ablations import (AGENT, CONTROL, IDM, LONG_COLS, NOVELTY, PLUS_AGENT, PLUS_COLS,  # noqa: E402
                               SCALE_COLS, TONIC_AGENT, TONIC_COLS)

OLD_DIR = {"full_lecun": "full_random", "ctec_drive_lecun": "ctec_drive_random", "frozen_target": "rnd",
           "uniform_policy": "random"}
V2 = {"full_lecun": "v2_agent_random", "ctec": "v2_ctec", "frozen_target": "v2_rnd", "uniform_policy": "v2_random"}
DECISIONS = 10_000  # per world
TRAP = "--trap-every 200 --trap-timeout 1000"


def runs(root: Path):
    """(arm, seed, script, arm args, run dir, the training job's id or '')."""
    for name, args in AGENT.items():
        for s in (0, 1, 2):
            d = root / V2[name] if (s == 0 and name in V2) else root / "abl" / f"{OLD_DIR.get(name, name)}_s{s}"
            yield name, s, "agent", args, d, ""
    for name, args in CONTROL.items():
        for s in (0, 1, 2):
            d = root / V2[name] if (s == 0 and name in V2) else root / "abl" / f"{OLD_DIR.get(name, name)}_s{s}"
            yield name, s, "ctec", args, d, ""
    for name, args in PLUS_COLS.items():
        for s in range(5):
            yield name, s, "ctec", f"--critic columns {args}".strip(), root / "plus" / f"{name}_s{s}", f"ABL_{name}_s{s}"
    for name, args in PLUS_AGENT.items():
        for s in range(5):
            yield name, s, "agent", args, root / "plus" / f"{name}_s{s}", f"ABL_{name}_s{s}"
    for name, args in NOVELTY.items():
        for s in range(5):
            if name == "frozen_target" and s < 3:
                continue  # the first matrix's (as above)
            yield name, s, "ctec", args, root / "novelty" / f"{name}_s{s}", f"ABL_{name}_s{s}"
    for cols, sub in ((TONIC_COLS, "tonic"), (LONG_COLS, "long")):
        for name, args in cols.items():
            for s in range(5):
                yield name, s, "ctec", f"--critic columns {args}".strip(), root / sub / f"{name}_s{s}", f"ABL_{name}_s{s}"
    for name, args in IDM.items():
        for s in range(5):
            yield name, s, "ctec", args, root / "idm" / f"{name}_s{s}", f"ABL_{name}_s{s}"
    for name, args in TONIC_AGENT.items():
        for s in range(5):
            yield name, s, "agent", args, root / "tonic" / f"{name}_s{s}", f"ABL_{name}_s{s}"
    for name, args in SCALE_COLS.items():
        for s in range(5):
            yield name, s, "ctec", f"--critic columns {args}", root / "scale" / f"{name}_s{s}", f"ABL_{name}_s{s}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("~/results_data/craftax"))
    ap.add_argument("--queue", type=Path, default=Path("~/runs/queue.json"))
    ap.add_argument("--runner", type=Path, default=Path(__file__).resolve().parent / "run_queue.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--order0", type=float, default=3000)
    ap.add_argument("--only", default="", help="comma list: these arms' tests only")
    ap.add_argument("--kind", choices=("trap", "do_check"), default="trap")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    code, out, root = a.code.expanduser(), a.out.expanduser(), a.root.expanduser()
    py = f"env nice -n 19 {a.python}"
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    keep = set(a.only.split(",")) if a.only else None
    import json

    qpath = a.queue.expanduser()
    queued = {j["id"] for j in json.loads(qpath.read_text())["jobs"]} if qpath.exists() else set()
    for name, seed, script, args, run, after in runs(root):
        if keep is not None and name not in keep:
            continue
        if a.kind == "do_check":
            if script != "ctec" or name == "uniform_policy" or "--core hybrid" in args:
                continue  # the agent's network and the hybrid core: not covered yet
            k += 1
            jid = f"DOCHK_{name}_s{seed}"
            if jid in queued:
                continue
            test = out / f"{name}_s{seed}"
            cmd = f"{py} tools/craftax_do_check.py --run {run} --out {test} > {test}.out 2>&1"
            argv = [a.python, str(a.runner), "--queue", str(a.queue.expanduser()), "add", "--id", jid, "--order",
                    str(a.order0 + k), "--cwd", str(code), "--gpu-any", "", "--mem", "0", "--cpu", "1",
                    "--ram", "2.5", "--cmd", cmd, "--note", f"Craftax DO check (can it ever fill the inventory): "
                    f"{name} seed {seed}"]
            if after:
                argv += ["--after", after]
            print(jid, "after=" + (after or "-"), "ok" if (after or (run / "final.pt").exists()) else "MISSING final.pt")
            if not a.dry_run:
                subprocess.run(argv, check=True, env=os.environ.copy())
            continue
        modes = ("none",) if name == "uniform_policy" else ("frozen", "learning")
        for mode in modes:
            k += 1
            test = out / f"{name}_s{seed}_{mode}"
            resume = "" if mode == "none" else f"--resume {run}/final.pt" + (" --frozen" if mode == "frozen" else "")
            if script == "ctec":
                dev = "--device cpu" if name == "uniform_policy" else "--device cuda:0"
                cmd = (f"{py} examples/craftax_ctec.py {args} {TRAP} {resume} --seed {seed + 100} "
                       f"--total-steps {16 * DECISIONS} {dev} --out {test} > {test}.out 2>&1")
                gpus, mem, cpu = ("", 0.0, 1.0) if name == "uniform_policy" else ("2060,P40", 2.0, 2.0)
            else:
                cmd = (f"{py} examples/craftax_agent.py {args} {TRAP} {resume} --seconds 0 "
                       f"--segments {DECISIONS // 32} --seed {seed + 100} --device cuda:0 --silent --out {test} "
                       f"> {test}.out 2>&1")
                gpus, mem, cpu = "P40,1080", 5.0, 2.0
            if gpus:
                cmd = f"bash tools/gpu_guard.sh --gpu $QUEUE_GPU -- {cmd}"
            jid = f"TRAP_{name}_s{seed}_{mode}"
            if jid in queued:
                continue
            argv = [a.python, str(a.runner), "--queue", str(a.queue.expanduser()), "add", "--id", jid, "--order",
                    str(a.order0 + k), "--cwd", str(code), "--gpu-any", gpus, "--mem", str(mem), "--cpu", str(cpu),
                    "--ram", "4.5" if script == "agent" else "2.5",
                    "--cmd", cmd, "--note", f"Craftax trap test: {name} seed {seed}, {mode}"]
            if after:
                argv += ["--after", after]
            ok = mode == "none" or after or (run / "final.pt").exists()
            print(jid, "after=" + (after or "-"), "ok" if ok else "MISSING final.pt")
            if not a.dry_run:
                subprocess.run(argv, check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
