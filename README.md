# sili_quartz

Working models and runnable examples. Research, prototypes and the journal
live in `sili_peridot`; this repo only holds things that work and the tests
that keep them working.

## Status

**Titans memory-as-context in PyTorch, learning beyond its attention window.**

| run (`examples/train_recall.py`) | result |
|---|---|
| in-context recall, attention only (`--gap 0 --no-memory`) | 1.0000 @ 400 steps |
| beyond-window recall, attention only (`--gap 16 --no-memory`) | 0.056 — at the 0.071 baseline, i.e. no leak |
| beyond-window recall, with memory (`--gap 16`) | 4/4 seeds learn: 1.0000 @ 150 steps (seeds 1, 2); 0.90 @ 800 (seed 0); 0.87 @ 1500, still falling (seed 3) |

Beyond-window means every (key, value) pair sits ≥ 16 tokens before its
query with an 8-token attention chunk, so only the memory can answer.

**Capacity, measured** (`examples/capacity_sweep.py`, train once at 4 pairs,
evaluate without retraining): recovered bindings saturate at **≈16 ≈ d_k/4**
for d_k=64 (acc ≈ 16/n beyond that: 32 pairs → 0.47, 64 → 0.25). Decay with
gap is mild — under 1 point per gap doubling out to 1024 tokens — and is a
training-quality effect, not intrinsic. That is ATLAS's O(d_k) cliff seen
directly. ATLAS's polynomial key features raised it at d=64 but were dropped
after failing at scale (below); the Omega window stays.

Two settings were necessary and are the defaults: writes keyed on the
*previous* token's representation (so a pair is stored as key→value), and
backprop through the memory across the whole episode (`tbptt_chunks`
spanning the gap). Without either, accuracy stalls around 0.2–0.3.

**Capability matrix, 3 GPUs in parallel** (`tools/run_batches.py`, 2026-11-15):
every switch setting still learns beyond-window recall, and omega costs no
bindings: at d=64, 32 live bindings, base recovers 18–19, **omega 28.3**. The
P40 is launch-latency-bound on tiny steps; give it the big-batch jobs.

**Family matrix** (same task, d=64, 32 live bindings): transformer fails as required;
**rmt recovers 1.5** (plateaus at 0.33 beyond-window: carries the set of values, never binds
key→value — 4 runs, m=4/16, ± curriculum); **titans 19.4**; **combined 23.7**. Details and
sources in `docs/PROPERTIES.md` rows 26–29.

**Long runs (40k steps, 128-key vocab, 64-binding probe, 7 seeds):** over the 6
seeds that train, combined recovers 55.9 ± 1.5 and titans 55.2 ± 1.8 of 64 in the
last 10k steps; combined is higher on 4 of 6 seeds. Seed 1 fails for both
(combined on its data stream alone). With the omega window titans trains on all
7 seeds (56.9 ± 2.0) and combined + omega on 6 (56.4 ± 2.1, best worst case);
no arm is ruled out, and all are being ported to sili. poly2 was dropped: with omega it
stalls at full size and at rank 16, and rank 16 alone fails to start on 1 of 2
seeds. `docs/results/` has the tables.

## Entry points

- **`examples/gamescaling_actor.py`** and **`examples/gamescaling_trainer.py`**: GameScaling-0.8B playing
  through robonet while a trainer on another GPU trains LoRA adapters on its stream online. Their defaults
  are the current setup (ENL33FN / EFX_ctl: energy, frustration and the effect reward,
  [docs/results/2026-12-20-energy-actor-combos.md](docs/results/2026-12-20-energy-actor-combos.md)); every
  other option is in `history/examples/*_2026-12-20.py`. Launching a session: see below.
- **`tools/run_queue.py`**: the GPU job queue (order, GPUs, dependencies).
- **`tools/health_card.py`**: one health card per run from its logs.
- **`tools/report.py`**: evaluate a group of runs (every applicable probe in `tools/probes/` on
  every checkpoint, the standard table with noise-floor marks, figures, time left).
- **`examples/train_recall.py`**: the memory-family recall task.
- Intrinsic RL work: [TODO_intrinsic_rl.md](TODO_intrinsic_rl.md); write-up in
  [docs/energy-controller/](docs/energy-controller/README.md).
- **`history/`** ([README](history/README.md)): retired code (Minecraft session control, the track A
  lineage, MI arms, global tethers, empowerment, old probes). Check it, with the research, before building
  a mechanism or starting a tournament: earlier versions of many ideas are there.

## Launching a session (needs a new launcher)

The Minecraft launcher (`history/tools/lineage/train_session3.sh`, with `history/tools/minecraft.py`) is
retired and passes the old flags. A launcher for a new environment (3D grid world, other RL test games) has to:

1. start the environment and a robonet endpoint that streams its screen and takes keys and mouse (or replace
   `make_client()` in the actor with the environment's own client: it needs `frame`, `frame_time`,
   `connect`, `run`, `set_want_control`, `stop`, `close`, and an executor that plays an `Action`);
2. make RUN/ and start the actor on the small GPU (fp16): `--log RUN/actor.jsonl --replay-dir RUN/replay
   --dose-file RUN/dose.json --energy-calibration CAL --energy-rates RATES [--seconds S]`;
3. once RUN/actor.jsonl has rows, start the trainer on the P40 (fp32, under `tools/gpu_guard.sh`):
   `--run RUN --energy-calibration CAL --energy-rates RATES [--seconds S]` (the same CAL and RATES, made
   for the base model by `history/tools/energy_calibrate.py`);
4. stop the trainer if the actor ends, and the actor if the trainer crashes; clear `/dev/shm/sq_lora_<RUN>`
   before reusing a run name; delete `RUN/replay/stream_*.pt` afterwards (they only serve the live learner).

Minecraft-only parts still in the code: the system prompt (`MINECRAFT_RULES`, `MINECRAFT_KEYS`), the chat-trap
test (`--inject-key T`, with `tools/probes/menu_share.py`'s HUD test), and the key vocabulary.

## Layout

```
sili_quartz/models/
  transformer.py   A  chunked causal attention, no memory        (control)
  rmt.py           B  passed state tokens (RMT)
  titans.py        C  memory as weights (Titans MAC + switches)
  combined.py      B+C (ARMT-style)
  memory.py        TitansMemory: eqs 10-15, Omega window, Law-5 gates
  common.py        shared Block + one segment mask
  *_sili.py        (planned) the same models on sili kernels, same tests
sili_quartz/tasks/recall.py    key-value recall with a gap; honest baseline; leak check
sili_quartz/energy/            per-neuron energy (dynamics, scan version, hooks), dose controllers
sili_quartz/rl/                actor objectives (input prediction, rewards), critic, continual LoRA, sync, twitches
sili_quartz/streaming/         the streaming GameScaling policy; replay of its stream; query slots
sili_quartz/utils/             support libraries (fast decoding)
history/                       retired code (README lists what each file was)
tools/probes/                  checkpoint and run probes (prediction, energy, repertoire, recurrence, ...)
tools/sims/, bend_proofs/      simulations and Bend proofs behind the energy and drive design
tools/setup/, tools/gpu/, tools/agent_safety/   machine setup for a training box
examples/                      train_recall.py --family …, capacity_sweep.py
tools/run_batches.py           integration batches across the 3 GPUs under tools/gpu_guard.sh
docs/PROPERTIES.md             what a working model must do, sourced, mapped to tests
docs/ARCHITECTURES.md          why these four families and not more
docs/UNUSUAL.md                where this project departs from standard practice (read first)
tests/                         fast unit tests; `-m integration` trains for real
```

## Run

```bash
pip install -e ".[dev]"
pytest                      # ~3 s
pytest -m integration       # ~2 min on a GPU
python examples/train_recall.py
```

## Roadmap

1. **This**: Titans working and learning in PyTorch, guarded by tests.
2. Replace kernels one at a time with sili CUDA kernels; each must pass the
   same unit tests as its OpenMP version. Known exception: Adam has no exact
   sili equivalent (sili's optimizer is single-state importance).
3. Grow `docs/PROPERTIES.md` from "todo" to "guarded" as the port proceeds.
