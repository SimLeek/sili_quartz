# Input prediction: make it work, then put it in the tree (started 2026-12-01)

Curiosity needs a working next-input predictor, and the other RL needs
curiosity. On 2026-12-01 we found that no run so far trained one. This file
tracks the methods (tried, being tested, planned), the plan from here to the
tournament runs, and the results so far. Update it whenever a run moves a
method.

## What "working" means

On a recording of mostly similar frames, the best a predictor can do is about
copy (the next frame equals this one), so the bar is:

- **Reach copy** on the input-side chunk with the senses fixed: the columns'
  error at or below copy's, per patch.
- **Beat copy where frames change**: below copy on the 10 % most-changed
  patches (local events).
- **Keep the input real**: copy's own error stays at its natural level (it
  falls toward 0 if the model makes frames alike, rises if it re-encodes them).
- **Hold up with the policy on**, in live play, and improve with curiosity
  moving the input.

## Methods (micro-todo)

Status: **fails**, **testing**, **in use**, **built** (not yet run), **planned**,
**fallback** (only if the above fail), **later**.

| method | source | status |
|---|---|---|
| Depth columns, one global vector (chunk tether: last action token's chunk average vs next frame's mean image input) | ours, first version | fails: never reached copy; not the intended design |
| 1x1 x depth columns per image token, raw vectors, loss relative to copy (`--tether tokens --tether-norm none`) | ours, the intended design | plateaus at 4-9x copy with energy off (A5); below copy in chunks 2-3 with energy on the inputs (A2); passes with frozen senses + energy on the input neurons (A6: below copy on the most-changed patches in every chunk after 2 h); energy off plateaus at 4-9x copy (A5) |
| Same, standardized per dimension by banks (`--tether-norm bank`) | ours | fails (frozen senses: 2-4x copy) |
| Width groups of 8 residual coordinates, projected target (`--tether-col-size 8`) | ours | fails (worse: uncorrelated) |
| Width groups of 8 MLP hidden units, projected target (`--tether-units mlp`) | ours | fails (A9: held-out 5.88 vs copy 4.18) |
| Fixed senses: vision tower frozen (`--freeze-visual`) | fixed target encoder: BYOL (Grill et al. 2020), I-JEPA (Assran et al. 2023) | in use for the diagnostics |
| Energy on the input neurons (`--energy-io --energy-io-side in`) as the collapse guard | ours | prevented collapse over 132 steps (global tether); re-encoded the input (per-token) |
| Slow (EMA) copy for the deeper chunks' targets | BYOL, I-JEPA, SPR (Schwarzer et al. 2021) | needed if deeper chunks are tethered: A6 made their inputs stop changing (change/power 0.4 -> 0.07) |
| Tether only chunk 1 (the frozen real input) | ours | testing (A7) |
| Energy's setpoint error back in the scan energy (`--energy-reactivity`): a required part of energy the fast version had dropped | ours (user) | in use at 1e-4: keeps the deep inputs changing (A8b); 0.01 swamps everything (A8), 1e-3 costs the predictor (A8c) |
| Change-driven energy (cost on |x(t) - x(t-1)| at the same patch) | ours | idea, if A8 is not enough |
| Curiosity reward from the predictor's surprise: per-patch column error beyond copy on the next frame | ICM (Pathak et al. 2017), on our columns | planned for stage B, beside energy + episodic |
| Curiosity reward from learning progress: how much that error fell on similar scenes | Schmidhuber 1991; Oudeyer et al. 2007 (robust to "noisy TV" frames) | planned for stage B |

The winner's reward (energy drive reduction + episodic novelty) does not use
the predictor: episodic novelty is "unlike what I have seen" on one layer, and
energy adds the same on internal neurons (static or chaotic activity is what it
must correct). The two predictor rewards tie curiosity to how well the
prediction works. Later, sleep (TODO section 3) should renormalize the
optimizer state so the policy, prediction and energy terms can share one
optimizer again.
| Variance term | VICReg (Bardes et al. 2022) | not planned (user: little help) |
| Error-weighted training: weight patches by how much they changed (`--tether-weight change`) | prioritized replay (Schaul et al. 2016) | in use |
| Separate learning rate for the predictor (`--lr-tether`); Adam caps each parameter's step near its lr, so loss weighting cannot do this. `--tether-precond adam` = a second AdamW; `shared` = step lr*g/(max(sqrt(v),|g|)+eps) with the policy Adam's v, no new state | ours | in use: B0 (adam) and B0b (shared) match with the policy on (chunk 1 most-changed 4.11 vs 4.12, 4.16 vs 4.18; 9.3 vs 9.0 s/step); shared is the default for stage B |
| Delta-rule surprise: the Gated DeltaNet layers' own prediction error on the next frame's tokens | fast weights (Schlag et al. 2021), DeltaNet (Yang et al. 2024) | planned as a probe (no new parameters) |
| Forward-model head from the columns, own optimizer | ICM (Pathak et al. 2017), BYOL-Explore (Guo et al. 2022) | fallback |
| Predictive-coding feedback: the prediction made after acting is fed into the next frame's columns | Rao & Ballard 1999, PredNet (Lotter et al. 2016), Feedback Transformer (Fan et al. 2020) | later (also gives the patch columns the same-turn action) |
| Per-position energy neurons (state per patch and channel, not per channel) | ours (user) | later |

## Plan

**A. Make the predictor viable** (P40, tether only, policy loss off, 30 min
each on the winner's replay; through `tools/run_queue.py`):
1. raw 1x1 columns, frozen senses, energy off (running);
2. raw, energy on the input neurons instead of freezing (the energy design);
3. raw, frozen senses + energy on the input neurons;
4. chunk size 6 (2 chunks tethered) against 4;
5. the raw run for 2 h (queued at order 15), to see whether it reaches copy.
Pass: the bar above on chunk 1, copy stable; chunks 2-3 not drifting.

**B. With the policy on** (live sessions, both GPUs): the winner's drives plus
the best predictor, the predictor on its own learning rate. Track column vs
copy error per patch over the session, plus the game scorecard.

**C. Score it in evaluation**: `tools/probes/world_model_probe.py --events --tokens`
scores the per-patch columns (built, being tested); next: add it to `eval_node.sh` and as a metric
in `svd_select.py` (copy-relative error on the most-changed patches, per
chunk), and rescore the existing nodes.

**D. Tournament**: rebuild the tree with the predictor as a required piece
(re-run root and the passing set), then the queue-26 carriers. The PR review
window opens here: the runs take days, so feedback or a merge can land while
they run.

## Runner

`tools/run_queue.py` keeps the queue in one JSON file (`~/runs/queue.json` on
Bee). `order` is the insertion index: lower runs sooner, and any number fits
between two others. `gpus` lists what a job needs (P40, 2060), `after` lists
jobs that must finish first, `status` hold skips a job. The runner re-reads the
file every 30 s, so edits apply live.

## Results so far

Tether-only diagnostics on the winner's replay, 30 min each, MSE in the last
fifth of the run (chunks 1-3), against copy:

| # | setup | column MSE | copy MSE | read |
|---|---|---|---|---|
| 1 | global tether, run settings (lr 5e-5, clip 1, energy 33) | 1.36, 1.18, 1.07 | 0.05, 0.39, 0.75 | fails |
| 2 | 1 + no clip | 1.40, 1.21, 1.03 | 0.04, 0.38, 0.67 | Adam: clip does not set step size |
| 3 | 2 + energy off | 1.26, 1.07, 0.85 | 0.05, 0.26, 0.49 | a little better, still fails |
| 4 | 3 + lr 1e-3 | 0.11, 0.08, 0.06 | 0.00, 0.00, 0.00 | collapse: vision tower made frames alike (patch_embed moved 16 %) |
| 5 | 4 + energy on the input neurons | 0.33, 0.64, 0.36 | 0.04, 1.49, 0.78 | no collapse; chunks 2-3 below copy (targets energy-perturbed) |
| 6 | per-token, banks, energy on inputs, lr 1e-3 | 1.74, 1.72, 1.72 | 1.70, 1.54, 1.48 | about copy; top-10 % chunk 1: 4.62 vs 5.78; input re-encoded (copy 0.26 -> 1.70) |
| 7 | per-token, banks, frozen senses, energy off | 0.45, 0.62, 0.38 | 0.14, 0.14, 0.08 | fails |
| 8 | 7 with 8-wide residual groups | 1.46, 1.42, 1.63 | 0.14, 0.15, 0.14 | fails, worse |
| 9 | per-token raw (the design), frozen senses, energy off (213 steps; shared the P40 with another trainer for ~3 min) | 5.25, 5.98, 3.70 | 1.0 (raw, relative to copy) | learning: falls 4x over the run (19.4 -> 5.3 in chunk 1 after an early spike), still 4-6x copy; top-10 % patches 9.8-11.0 vs copy 6.9-7.9 |

| A2 | per-token raw, energy on the input neurons (dose 33), vision trainable (135 steps) | 4.70, 0.90, 0.90 | 1.0 (raw, relative to copy) | chunks 2-3 below copy (top-10 %: 1.11 vs 1.42, 1.20 vs 1.44), against 6.0 / 3.7 for #9 with energy off; chunk 1 unstable (spike 10.8: its target, the vision output, moves). Copy-relative units hide copy drift: log raw copy too |
| A5 | #9 for 2 h (815 steps) | 8.72, 8.29, 4.09 | 1.0 (raw) | plateaus after ~300-500 steps at 4-9x copy (top-10 %: 10.7-13.0 vs 6.3-7.9); #9's fall was recovery from its early spike. With energy off and fixed senses, the raw columns do not reach copy |
| A3 | per-token raw, frozen senses + energy on the input neurons (165 steps) | 1.77, 1.28, 1.07 | 1.0 (raw) | at copy: top-10 % 4.21 vs 4.35 (chunk 1, slightly below), 2.65 vs 2.65, 2.47 vs 2.48; chunk 1 raw copy flat (input stable). Chunks 2-3 raw copy fell 5-9x early then held: layers 0-7 dropped most of the frame-to-frame variation they add over the embedding (EMA-target case). Best so far; energy is the difference from A5 |
| A6 | A3 for 2 h (696 steps) | 1.63, 1.19, 1.03 | 1.0 (raw) | **passes the bar**: below copy on the most-changed patches in every chunk (4.04 vs 4.39, 2.74 vs 2.78, 2.71 vs 2.77), still improving; raw copy flat in all chunks. Chunk 1 overall 1.63 = small errors on still patches, which change weighting barely trains |
| A4b | A3 with chunk 6 (2 tethered), 30 min | 1.75, 1.04 | 1.0 (raw) | top-10 % 4.08 vs 4.41, 2.34 vs 2.45: slightly better than chunk 4 at equal time |
| A7 | A6 settings, only chunk 1 tethered, 1 h (348 steps) | 1.43 | 1.0 (raw) | top-10 % 3.96 vs 4.46 (11 % below copy; A6 managed 8 % in 2 h) |
| A8 | A6 (3 chunks) + energy setpoint error 0.01 (332 steps) | 5.12, 2.37, 1.56 | 1.0 (raw) | the setpoint term swamps the tether: energy_aux median ~431k (3.2M -> 308k) vs tether ~2, grad norm ~748 (tether-only runs 2-10); columns never learn. Deep raw copy rose instead of falling (no static collapse). The term sums over tokens x neurons x sites, so 0.01 is ~100x too strong here: sweep 1e-4 (A8b) and 1e-3 (A8c), chunk 1 only |

**Sweep, chunk 1 tethered (1 h each; held-out probe on the curio replay):**

| run | train: chunk 1 top-10 % col / copy | held-out chunk 1 all | held-out top-10 % col / copy | held-out deep change/power, chunks 2-4 |
|---|---|---|---|---|
| base | | 1.58 | 4.28 / 4.18 | 0.33, 0.41, 0.43 |
| A7 (no setpoint error) | 3.97 / 4.48 | 1.35 | 3.64 / 4.18 (-13 %) | 0.17, 0.20, 0.25 |
| A8b (setpoint error 1e-4) | 4.44 / 4.54 | 1.34 | 3.91 / 4.18 (-6 %) | 0.33, 0.31, 0.31 |
| A8c (setpoint error 1e-3) | 5.45 / 4.54 | 1.64 | 4.25 / 4.18 (~copy) | 0.38, 0.37, 0.38 |
| A9 (MLP-unit columns, 8 wide) | 5.04 / 4.54 | 2.80 | 5.88 / 4.18 | 0.21, 0.21, 0.28 |

Energy's setpoint error keeps the deeper inputs changing with the frame (back to
about base at 1e-4) at some cost to the predictor; 1e-4 is the balance. MLP-unit
columns fail. **B1** (the first live run on this): the winner's drives with the
A8b predictor, policy on, the predictor on its own update (`--lr-tether 1e-3
--tether-precond shared`), 2 h, then the held-out probe and eval_node.

**Live, policy on: the predictor's learning rate breaks behaviour at 1e-3.** B1 (predictor
`--lr-tether 1e-3`, setpoint error 1e-5): within 20 min nearly every action carried scroll 5,
the mouse shrank from ~32 to ~8 px, then Tab filled every sub-step, starting with the first
updates (policy grad norms 106-767). Diagnostics, 40 min each: B1a (no setpoint error) still
degrades (scroll 0.2-0.6, W gone, distinct actions 179); B1b (predictor at 1e-4, setpoint
error on) plays normally (scroll 0.01-0.11, mouse 12-48 px). The fast predictor update on
the shared adapters bends the policy's outputs; the setpoint error adds to it. Live runs use
`--lr-tether 1e-4`; B1c is the corrected B1.

**Observed live (user, 2026-12-03, ~1:30 AM AZ), R2 = B3 without the energy reading (predictor,
setpoint-distance reward, scalar critic):** the first run that looks like someone trying to
figure Minecraft out: mouse moves to menu buttons, and it clicked "Open Pack Folder" several
times to see the file manager over the game (the least Minecraft-like frame reachable: high
episodic novelty), then stopped on its own as that wore off. Earlier it pressed T (chat) and
did not know Enter or Esc closes chat; the user pressed Esc once (one manual intervention in
this run). B3 / B3v (with the energy reading) froze the camera and flipped menus instead.

**Held-out check of A7** (same probe): chunk 1 all 1.35 (base 1.58), most-changed 3.64 vs copy 4.18 (13 % below), big jumps 0.97. The deeper inputs still lose frame-to-frame change, though much less than A6: change/power of the chunk 2-6 inputs 0.17 / 0.20 / 0.25 / 0.29 / 0.37 (base 0.33 / 0.41 / 0.43 / 0.45 / 0.44; A6 0.11 / 0.07 / 0.07 / 0.14 / 0.15). Cause: chunk 1's column averages the residual at layers 1-4, and layer 4's output is also the next chunk's input, so predicting the next frame pulls it toward a prediction (less frame-specific detail). The residual stream carries both the prediction and the feed-forward signal. Next: A8 (A7 + energy setpoint error), then prediction carried by a subset of units (`--tether-units mlp`).

**Held-out check of A6** (`world_model_probe --events 160 --tokens` on the curio run's replay, never trained on): chunk 1 beats copy on the most-changed patches by 12 % (3.70 vs 4.18; base 4.28) and is below copy overall on big-jump events (0.97). But the deeper inputs stopped changing with the frame: change / power of the chunk inputs fell from 0.33 / 0.41 / 0.43 (chunks 2-4, base) to 0.11 / 0.07 / 0.07. The tether trained layers 0-11 to strip frame-dependent variation so the deeper targets became trivial (the same setup error as the vision collapse, one level down). So A6's chunk 2-3 "below copy" is mostly that shortcut; chunk 1 (frozen target) is the real predictor. Next: tether only chunk 1 (A7), or EMA targets for the deeper chunks.

Per-node probe of the existing checkpoints (global columns, 126 test events):
no checkpoint's columns predicted the next input (column R^2 at or below -1
in every chunk, gain -1.3 to -2.0 against copy); Root_g's checkpoint equals
the base weights.
