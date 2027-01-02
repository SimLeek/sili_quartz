"""Play Pokémon Red / Blue in N persistent worlds at once (sili_quartz/worlds/pokemon.py), every screen shown
in one displayarray window, progress logged per world. The policy is uniform for now (every button equally
likely: the floor any agent must beat); agents plug in through PokemonWorlds.step like CraftaxWorlds.

    python examples/pokemon_play.py --rom ~/roms/pokemon_blue.gb --out ~/results_data/pokemon/RUN
        [--worlds 16] [--steps 100000] [--state after_intro.state] [--silent] [--show-every 1]

Logs RUN/log.jsonl (every --report-every decisions: steps per second and the mean progress over worlds)
and RUN/coverage.json at the end (every world's progress).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sili_quartz.worlds.pokemon import PokemonWorlds  # noqa: E402
from sili_quartz.worlds.tiles import tile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100_000, help="decisions per world")
    ap.add_argument("--state", default=None, help="a PyBoy save state to start every world from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--silent", action="store_true")
    ap.add_argument("--show-every", type=int, default=1)
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--report-every", type=int, default=500)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    worlds = PokemonWorlds(a.worlds, a.rom, seed=a.seed, state=a.state)
    shown = None
    if not a.silent:
        from displayarray import StreamDisplay  # moderngl branch

        try:
            shown = StreamDisplay(a.out.name, shared=True)
        except TypeError:
            shown = StreamDisplay(a.out.name)
    log = (a.out / "log.jsonl").open("w")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        out = worlds.step(rng.integers(0, worlds.n_actions, a.worlds))
        if shown is not None and step % a.show_every == 0:
            if shown.exited():
                shown = None
            else:
                shown.send([tile(out["frames"], a.scale)])
        if step % a.report_every == 0 or step == a.steps:
            row = {"step": step, "t": round(time.time() - t0, 1),
                   "steps_per_s": round(step * a.worlds / (time.time() - t0), 1),
                   "changed": round(float(out["changed"].mean()), 3), "progress": worlds.report()["mean"]}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    (a.out / "coverage.json").write_text(json.dumps(worlds.report(), indent=1))
    worlds.close()


if __name__ == "__main__":
    main()
