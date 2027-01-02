"""Submit the Craftax-Classic ablation matrix to the run queue: every arm x seeds 0, 1, 2, 1M steps each (16 worlds
x 62,500), packed onto the GPUs (tools/run_queue.py: agents on the P40, the small controls on the 2060 first).

    python tools/craftax_ablations.py --code ~/sq_abl --out ~/results_data/craftax/abl [--seeds 0,1,2]
        [--skip full_lecun:0,full_zero:0,...] [--dry-run]

Our agent (examples/craftax_agent.py), each arm one change from the full agent (LeCun init):
  full_lecun, full_zero (zero init); without one reward drive: no_energy_drive, no_episodic, no_progress,
  no_noop_dev; without the health dual: no_health; without the decoder's energy effects: no_decoder_energy;
  without Twitch: no_twitch; C-TeC's reward in place of the energy drive: ctec_drive_lecun, ctec_drive_zero;
  and that with the decoder's energy and health dual off: ctec_drive_no_energy; with PPO's usual entropy
  bonus, which our learner lacks: entropy_bonus (2027-01-01).
Controls (examples/craftax_ctec.py), never trained on the game's reward: ctec (as published), ctec_columns
(its critic as heads on its own GRU), frozen_target (frozen-target novelty, i.e. RND), uniform_policy (every action equally likely, CPU only).

--matrix plus (2026-12-25): the agent's pieces added one at a time to C-TeC with its critic on its own GRU
(the best arm above), seeds 0-4: cols (as is), cols_silu (SiLU for ReLU), cols_energy (SiLU + the agent's
energy at each weight's input), cols_energy_zero (and zero init), cols_twitch, cols_episodic, cols_progress,
cols_noop_dev (with its next-frame predictor), cols_energy_drive (cols_energy + the energy reward),
cols_health; and the agent with C-TeC's learner (agent_ctec_learner) next to the agent as is (full_lecun,
seeds 3-4 here, 0-2 in the first matrix).

--matrix novelty (2026-12-25): frozen-target novelty (RND) next to the same with a learned target network,
by JEPA (jepa_target) or JEPA + VICReg (jepa_vicreg_target), seeds 0-4 (frozen_target 0-2 in the first matrix).

--matrix scale (2026-12-25): C-TeC-columns scaled (user: columns mean less duplication, leave performance to
scale), seeds 0-4: GRU width 1024 / 2048 / 4096 (one layer), GRU depth 2 / 4 / 8 (width 512), the GRU keeping
its state across deaths (no_reset: the hybrid core's matched control), and the hybrid decoder core (3 Gated
DeltaNet : 1 attention) at 4 layers x 512, 8 x 512 and 4 x 1024. The base (one GRU layer, 512) is "cols" in
--matrix plus.

A seed sets the worlds and the model's initialization alike, so arms with the same seed play the same worlds.
Order: seed-major (a whole seed of every arm before the next seed), controls first within a seed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

STEPS = "--seconds 0 --segments 1953"  # 1953 segments x 32 decisions = 62,496 steps per world
CTEC_ONLY = "episodic,progress,noop_dev,ctec"
AGENT = {
    "full_lecun": "--init lecun",
    "full_zero": "--init zero",
    "no_energy_drive": "--init lecun --reward episodic,progress,noop_dev",
    "no_episodic": "--init lecun --reward energy,progress,noop_dev",
    "no_progress": "--init lecun --reward energy,episodic,noop_dev",
    "no_noop_dev": "--init lecun --reward energy,episodic,progress",
    "no_health": "--init lecun --w-health 0",
    "no_decoder_energy": "--init lecun --no-decoder-energy",
    "no_twitch": "--init lecun --no-twitch",
    "ctec_drive_lecun": f"--init lecun --reward {CTEC_ONLY}",
    "ctec_drive_zero": f"--init zero --reward {CTEC_ONLY}",
    "ctec_drive_no_energy": f"--init lecun --reward {CTEC_ONLY} --no-decoder-energy --w-health 0",
    "entropy_bonus": "--init lecun --entropy-w 0.01",
}
PLUS_COLS = {
    "cols": "",
    "cols_silu": "--act silu",
    "cols_energy": "--act silu --energy",
    "cols_energy_zero": "--act silu --energy --init zero",
    "cols_twitch": "--twitch",
    "cols_episodic": "--drives episodic",
    "cols_progress": "--drives progress",
    "cols_noop_dev": "--drives noop_dev",
    "cols_energy_drive": "--act silu --energy --drives energy",
    "cols_health": "--health",
}
SCALE_COLS = {
    "gru_w1024": "--layer-size 1024",
    "gru_w2048": "--layer-size 2048",
    "gru_w4096": "--layer-size 4096",
    "gru_d2": "--layers 2",
    "gru_d4": "--layers 4",
    "gru_d8": "--layers 8",
    "gru_no_reset": "--no-reset",
    "hybrid_d4": "--core hybrid --layers 4",
    "hybrid_d8": "--core hybrid --layers 8",
    "hybrid_d4_w1024": "--core hybrid --layers 4 --layer-size 1024",
}
# agent_lecun: the full agent (as full_lecun in the first matrix) after the progress drive's random projection
# was removed (2026-12-25), all 5 seeds here
PLUS_AGENT = {"agent_ctec_learner": "--init lecun --learner ctec", "agent_lecun": "--init lecun"}
# --matrix tonic: the escape pieces from our own proofs (bend_proofs/escape_drive, empowered_escape), as the
# Minecraft actor that won had them: Twitch with the tonic floor; floor + frustration + the effect reward
TONIC_COLS = {"cols_tonic": "--twitch --tonic", "cols_tfn": "--twitch --tonic --frustration --drives noop_dev"}
TONIC_AGENT = {"agent_tonic": "--init lecun --tonic"}
# --matrix long: GRU vs the hybrid at 1024 frames of context, 10M steps, plateaus fitted (tools/learning_curves.py)
LONG_COLS = {"long_gru": "", "long_gru_no_reset": "--no-reset",
             "long_hybrid_ctx1024": "--core hybrid --context 16",
             "long_hybrid_ctx1024_ebptt": "--core hybrid --context 16 --ebptt"}
# --matrix idm: inverse dynamics / latent state filtering (user 2026-12-25): ICM as published, RND-style novelty
# against an inverse-dynamics-trained target, and an inverse-dynamics loss on C-TeC-columns' own columns
IDM = {"icm": "--method icm", "idm_target": "--method idm_target", "cols_idm": "--critic columns --idm-aux"}
NOVELTY = {"frozen_target": "--method frozen_target", "jepa_target": "--method jepa_target",
           "jepa_vicreg_target": "--method jepa_vicreg_target"}
CONTROL = {
    "ctec": "",
    "ctec_columns": "--critic columns",
    "frozen_target": "--method frozen_target",
    "uniform_policy": "--uniform-policy",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, required=True, help="the code checkout the jobs run from")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--queue", type=Path, default=Path("~/runs/queue.json"))
    ap.add_argument("--runner", type=Path, default=Path(__file__).resolve().parent / "run_queue.py")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--matrix", choices=("first", "plus", "scale", "novelty", "tonic", "long", "idm"), default="first")
    ap.add_argument("--only", default="", help="comma list: submit only these arms")
    ap.add_argument("--skip", default="", help="name:seed,... already run elsewhere")
    ap.add_argument("--order0", type=float, default=1000)
    ap.add_argument("--agent-mem", type=float, default=5.0, help="after the leak fix: 3.4 GiB peak, 4.65 in nvidia-smi")
    ap.add_argument("--control-mem", type=float, default=1.5)
    ap.add_argument("--extra", default="", help="flags added to every run, e.g. the chat trap: '--trap-every 2500'")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    code, out = a.code.expanduser(), a.out.expanduser()
    skip = {tuple(x.split(":")) for x in a.skip.split(",") if x}
    py = f"env nice -n 19 {a.python}"
    jobs = []
    cols = {"plus": PLUS_COLS, "scale": SCALE_COLS, "tonic": TONIC_COLS, "long": LONG_COLS}.get(a.matrix)
    control = {k: f"--critic columns {v}".strip() for k, v in cols.items()} if cols else (
        {"novelty": NOVELTY, "idm": IDM}.get(a.matrix, CONTROL))
    agent = {"plus": PLUS_AGENT, "scale": {}, "novelty": {}, "tonic": TONIC_AGENT, "long": {}, "idm": {}}.get(a.matrix, AGENT)
    if a.only:
        keep = set(a.only.split(","))
        control = {k: v for k, v in control.items() if k in keep}
        agent = {k: v for k, v in agent.items() if k in keep}
    for si, seed in enumerate(int(s) for s in a.seeds.split(",")):
        k = 0
        for name, args in control.items():
            k += 1
            run = out / f"{name}_s{seed}"
            steps = "1e7" if a.matrix == "long" else "1e6"
            cmd = f"{py} examples/craftax_ctec.py {args} {a.extra} --seed {seed} --total-steps {steps} --out {run} > {run}.out 2>&1"
            if name == "uniform_policy":
                jobs.append((name, seed, k, "", 0.0, 1.0, cmd.replace(" > ", " --device cpu > ", 1)))
            else:
                cmd = cmd.replace(" > ", " --device cuda:0 > ", 1)
                mem = a.control_mem + (0.5 if "--energy" in args else 0.0) + (4.0 if "4096" in args else 0.0)
                gpus = "2060,P40,1660,1080,Ti"
                if "--context 16" in args:  # 1024 frames: 4-8 GiB
                    mem, gpus = (9.0, "P40") if "--ebptt" in args else (5.0, "P40,1080,Ti")
                jobs.append((name, seed, k, gpus, mem, 2.0,
                             f"bash tools/gpu_guard.sh --gpu $QUEUE_GPU -- {cmd}"))
        for name, args in agent.items():
            k += 1
            run = out / f"{name}_s{seed}"
            cmd = (f"bash tools/gpu_guard.sh --gpu $QUEUE_GPU -- {py} examples/craftax_agent.py {args} {a.extra} {STEPS} "
                   f"--seed {seed} --device cuda:0 --silent --out {run} > {run}.out 2>&1")
            jobs.append((name, seed, k, "P40,1080,Ti", a.agent_mem, 2.0, cmd))
    out.mkdir(parents=True, exist_ok=True)
    for name, seed, k, gpus, mem, cpu, cmd in jobs:
        if (name, str(seed)) in skip:
            continue
        jid = f"ABL_{name}_s{seed}"
        order = a.order0 + 100 * seed + k
        argv = [a.python, str(a.runner), "--queue", str(a.queue.expanduser()), "add", "--id", jid, "--order",
                str(order), "--cwd", str(code), "--gpu-any", gpus, "--mem", str(mem), "--cpu", str(cpu),
                "--ram", "4.5" if "craftax_agent.py" in cmd else "2.5",  # host RAM, measured on ai0
                "--cmd", cmd, "--note", f"Craftax ablation {name} seed {seed}"]
        print(jid, order, gpus or "cpu", mem, cpu)
        if not a.dry_run:
            subprocess.run(argv, check=True, env=os.environ.copy())


if __name__ == "__main__":
    main()
