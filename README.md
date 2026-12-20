# sili_quartz

Working models and runnable examples. Research, prototypes and the journal
live in `sili_peridot`; this repo only holds things that work and the tests
that keep them working. Retired code is in [history/](history/README.md).

## Status

**An actor that learns online from its own energy and curiosity.** GameScaling-0.8B plays through
robonet (`examples/gamescaling_actor.py`, fp16 on one GPU) while a trainer (`examples/gamescaling_trainer.py`,
fp32 on another) trains LoRA adapters on its stream and sends them back every step.

The current setup (ENL33FN / EFX_ctl, user decision 2026-12-20,
[docs/results/2026-12-20-energy-actor-combos.md](docs/results/2026-12-20-energy-actor-combos.md)):

- per-neuron energy (`sili_quartz/energy/energy_scan.py`) on actor and learner, dose 0.33;
- rewards: energy setpoint, episodic novelty, learning progress, and the effect reward (`noop_dev`: how much
  the chosen action changed the next screen against an idle action, per cell over the predictor's residual
  variance), each standardized in the reward mix; a value critic on the energy reward that steers only once
  it beats the plain baseline;
- query-slot input prediction (`--tether=tokens`) as the world model;
- frustration: the critic's falling advantage raises a drive signal, whose bursts twitch the action columns
  and wake shut-off neurons.

Escapes 77% of chat traps (median 2.9 s), prediction improves on copying the last screen (2.0 → 1.35
over 2 h), no NaN or runaway gradient.

## Entry points

- **`examples/gamescaling_actor.py`** and **`examples/gamescaling_trainer.py`**: the actor and its trainer.
- **`tools/run_queue.py`**: the GPU job queue (order, GPUs, dependencies); `tools/runner_dashboard.py` shows it.
- **`tools/health_card.py`**: one health card per run from its logs.
- **`tools/report.py`**: evaluate a group of runs (every applicable probe in `tools/probes/` on
  every checkpoint, the standard table with noise-floor marks, figures, time left).
- Intrinsic RL work: [TODO_intrinsic_rl.md](TODO_intrinsic_rl.md); write-up in
  [docs/energy-controller/](docs/energy-controller/README.md).

## Layout

```
sili_quartz/energy/            per-neuron energy (dynamics, scan version, hooks), meters
sili_quartz/rl/                actor objectives (input prediction, rewards), critic, continual LoRA, sync, twitches
sili_quartz/streaming/         the streaming GameScaling policy; replay of its stream; query slots
sili_quartz/utils/             support libraries (fast decoding)
tools/probes/                  checkpoint and run probes (prediction, energy, repertoire, recurrence, ...)
tools/sims/, bend_proofs/      simulations and Bend proofs behind the energy and drive design
tools/setup/, tools/gpu/, tools/agent_safety/   machine setup for a training box
docs/UNUSUAL.md                where this project departs from standard practice (read first)
docs/results/                  every run's write-up
history/                       retired code (memory families, Minecraft session control, old probes)
tests/                         fast unit tests
```

## Run

```bash
pip install -e ".[dev]"
pytest
```
