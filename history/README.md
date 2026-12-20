# history

Code that no longer runs in this repo's current work, kept searchable. Paths mirror where each file
used to live (`history/tools/probes/x.py` was `tools/probes/x.py`). Nothing here is tested or
importable as installed; check out the commit a result names to rerun it.

| path | what it was |
|---|---|
| `sili_quartz/models/`, `sili_quartz/tasks/`, `examples/train_recall.py`, `examples/capacity_sweep.py`, `tests/test_mac.py`, `test_memory.py`, `test_ebptt.py`, `test_recall.py`, `tools/run_batches.py`, `docs/PROPERTIES.md`, `docs/ARCHITECTURES.md` | the memory families (transformer, RMT, Titans MAC, combined) on key-value recall, e-BPTT, and their GPU batches |
| `examples/model_collapse.py`, `examples/proven/loop_test.py` | energy on a small LM: model collapse (P-2) and the loop test (P-1) |
| `tools/minecraft.py`, `tests/test_minecraft_tools.py`, `tools/lineage/` (incl. `train_session3.sh`) | launching, resetting and watching Minecraft; one training session; the track A lineage (scorecards, selection, sweeps, queues) |
| `examples/reasoning_probe.py`, `tools/probe_repetition.py` | reading GameScaling's thoughts while it plays Minecraft |
| `tools/reinit_layers.py`, `tools/scramble_keys.py`, `tools/probes/randinit_report.py`, `tools/probes/noise_floor.py` | random-init checks and the lineage noise floor |
| `tools/probes/trap_ranking.py`, `trap_ranking2.py` | empowerment estimators ranked on Minecraft trap states |
| `tools/probes/empowerment_check.py`, `interest_probe.py` (+ test), `self_critic_probe.py` | probes of RL pieces no longer used (state empowerment, interestingness, the model as its own critic) |
| `examples/gamescaling_trainer_2026-12-20.py`, `examples/gamescaling_actor_2026-12-20.py` | the trainer and actor with every option before they were cut to the ENL33FN / EFX_ctl setup (window replay, MI arms, other rewards, critics and drive signals; random, slow and merged-weight-sync actors, thoughts, interoception, output energy, tonic drive, mouse twitches, the simulated death screen) |
| `examples/gamescaling_trainer_8de9fdc.py` | the trainer with every tether and reward option before 524b5ac |
| `sili_quartz/history/` | predictive information (the MI arms) and the global tethers |
| `sili_quartz/rl/empowerment.py` | state empowerment through the input tether |
| `sili_quartz/streaming/sim_screen.py` (+ test) | a simulated Minecraft death screen in place of robonet |
| `sili_quartz/rl/actor_objective_2026-12-20.py`, `continual_2026-12-20.py`, `tests/test_actor_objective_2026-12-20.py` | the full modules before the retired parts were cut: output energy, output tether, Clip-Cov / KL-Cov, RND, input-share band, boredom, the row-norm band |

## The memory families (moved from the top-level README, 2026-12-20)

### Status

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

### Roadmap

1. **This**: Titans working and learning in PyTorch, guarded by tests.
2. Replace kernels one at a time with sili CUDA kernels; each must pass the
   same unit tests as its OpenMP version. Known exception: Adam has no exact
   sili equivalent (sili's optimizer is single-state importance).
3. Grow `docs/PROPERTIES.md` from "todo" to "guarded" as the port proceeds.
