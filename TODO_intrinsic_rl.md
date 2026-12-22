# TODO: intrinsic RL (track A)

Training GameScaling-0.8B on Minecraft through robonet with no extrinsic reward: a
next-input predictor for curiosity, energy as the health and reward signal, critics,
controllers, and how to evaluate all of it. Split from [TODO.md](TODO.md) on
2026-12-06. Before merging PR #8: [MERGE_PLAN.md](MERGE_PLAN.md). Write-up in paper
order: [docs/energy-controller/](docs/energy-controller/README.md); results so far:
[3-results.md](docs/energy-controller/3-results.md). Read
[docs/UNUSUAL.md](docs/UNUSUAL.md) before proposing a mechanism.

Runs go through `tools/run_queue.py` (`~/runs/queue.json` on the training machine).
Runs are 2 h each by default (the defaults below); several can be queued and any
new arm can be slotted in after the run in progress.

## Wrapping up Minecraft (user, 2026-12-16)

1. **Energy setup study** (running, ends ~23:30 AZ 12-17; decision ~00:30 AZ 12-18).
   Arms: ENR (reference), ENP1 (+ per-neuron setpoints), ENP2 (+ actor tonic 0.02),
   ENP3 (+ frustration channel), ENP1L3 (ENP1 with learner dose 3); 3 seeds each.
   Graded with run_scorecard vs Root_g, health, trap metrics, forced share, LoRA audit.
   Background: [energy dose study](docs/results/2026-12-16-energy-dose-study.md).
2. **Reruns on the winning energy setup** (~32 h, through 12-19): the energy-based trap
   arms (B, C and T0/A seeds lost to the stale-adapter bug) and the mixed methods (CMB2_n3,
   C1_notwitch, PG2_pred_critic, FX4_twitch). Not the other energy runs.
3. **Then:**
   - Minecraft work moves into `history/`. **Done 2026-12-20** (cd7e044, 97ecc3b, d5710d6); the setup kept
     is ENL33FN / EFX_ctl ([docs/results/2026-12-20-energy-actor-combos.md](docs/results/2026-12-20-energy-actor-combos.md)).
   - Most RL code stays: for most pieces it was never shown that they are *not* needed.
   - Move to MiniWorld or similar setups: many more puzzles and traps, far fewer menus.
   - Run small zero / random / infinitesimal-init Qwen-like models side by side, so many
     experiments run at once and answers come faster and cleaner.

## Run plan (queued 2026-12-08, snapshot 4067900; ~4-5 days on Bee)

Order, each live run 2 h through `train_session3.sh`, one after another, all after the new-defaults
smoke test (DEF_smoke, 10 min offline on B1c's replay):
1. **RPT_G0** (merge-blocking): `tools/report.py` on B1c x3, R2 x4, U1, W1, W2, R2e, R5, last
   checkpoints. Gives the noise floor, W1 against B1c (closes "Code changes"), the first real report
   and eval suite (closes "Evaluation"), and the unread U1 / R2e / R5 readings.
2. **G1, new defaults** (N1 x3): R2's configuration with the 2026-12-08 defaults: setpoint 0.03 per
   token (R2 ran at 1e-5 summed = 0.027), both KLs at 0.05 (R2: none), wake 1e-2, step meter.
   Against R2 x4 this is the KLs' effect; the three repeats are the new noise floor.
3. **G2, energy arms** (two seeds each): KL off / population only / per-unit only; setpoint 0.01 and
   0.1 per token; step trust 0.07; wake off; dose fixed:16 and fixed:66.
4. **G3**: uniform tether weighting (U1) and energy to the critic only (R2e) on the new defaults,
   two seeds each.
5. **RPT_G123** (new runs + R2 x4) and **RPT_G0_all** (every checkpoint, curves).
Differences between arms are only the listed flag (same snapshot, dose, length, actor flags).
Not queued, because they need code first: action-aware prediction (10b), the critic fixes, critic
groups on the fixed critic, live p < 1. After the first readings: third seeds where two seeds
disagree, and offline A8b-family runs read with probe v4 (graph-dead vs conditional).

## Next round's arms (added after this batch)

- [ ] **Mouse-button debounce** (user, 2026-12-09: an arm, since it changes what the model learns from):
      actor `--button-release-steps 2` against 1 (off), on whichever models go ahead after RPT_G123.
      Why: the model holds a button by repeating it in every 33 ms step. Sampling drops it from single
      steps: LB median hold 2 steps in every run (t_A1-act ... t_N1), max 115. About half of all gaps are
      1-2 steps (N1: 5201 1-step + 3271 2-step of 13805), and only 6-25 holds per 2 h run reach 1 s. A
      Minecraft client tick (50 ms) that sees attack up stops block breaking and resets its progress
      (dirt by hand ~23 steps, logs ~90). Robonet holds a button fine (pyautogui mouseDown until mouseUp,
      no button watchdog). 2 = gaps shorter than one tick are ignored, derived from the tick, not tuned;
      presses stay immediate, so 1-step clicks (menus, respawn) still click. A 2-step gap then becomes a
      33 ms release, which the game sees about 2 times in 3, as now. Read: hold-length histogram (from
      `text`), `button_filled`, blocks broken / items picked up, the energy and novelty rewards on hold
      chunks vs click chunks (clicking in the air swings the arm every click, holding swings once: the
      visual-change rewards may favour clicks).


## Kept on the model (proven or mostly proven)

Evidence in [3-results.md](docs/energy-controller/3-results.md); one run each unless
noted, so read the size of each gap against the noise floor once it is measured.

- **A 1x1 x depth column predictor of the next input** (`--tether tokens
  --tether-col-size 1 --tether-norm none --tether-chunks=1`): it can be learned, and it
  is necessary. The transformer does not predict its input this way on its own: the
  base model's columns are far worse than copying the frame, and the run without the
  predictor (R4) is the worst at prediction (skill -0.37, held-out top -0.016).
- **Fixed senses** (`--freeze-visual`): a target produced by trained weights collapses
  (at lr 1e-3 the vision tower made every frame alike).
- **The predictor's own learning rate** (`--lr-tether 1e-4 --tether-precond shared`):
  Adam caps each parameter's step near its lr, so loss weighting cannot speed the
  predictor up. 1e-3 broke live behaviour (B1, B1a), 1e-4 works (B1c). Training at the
  policy's lr (A10, 5e-5) learns too slowly for 2-4 h runs, but is kept as the target
  for long training (user): these models train far longer than our runs.
- **Energy's setpoint error** (`--energy-reactivity`, 1e-5 live, 1e-4 offline): a
  required part of energy. Without it (R5) the energy objective got worse over the run
  (1.37 -> 1.43), the only run where it did.
- **Energy setpoint distance as an RL reward** (`--energy-reward setpoint
  --setpoint-weights middle`): the energy objective falls in every run that has it.
  The bucket reward (share of forced or shut-off neurons) trains it less well, and it
  gives no gradient inside its band.

## Tested and dropped (code in `history/sili_quartz/history/` or removed)

- One global prediction vector from the last action token (chunk tether): never
  reached copy.
- Per-dimension bank standardization (`--tether-norm bank`), width groups of 8
  (`--tether-col-size 8`), MLP-unit groups (`--tether-units mlp`): worse than raw 1x1.
- Tethering chunks 2-4: the deeper inputs stop changing (change/power 0.4 -> 0.07).
- Mutual-information objectives (PredictiveInfo, pointwise MI): found static screens.
- The action-entropy guard: trained the output to be random.
- Split layers, each with only its own signals (`--split-layers`, B4): worse on most
  columns. Layer-split Adam needs all the signals in every layer (user).
- An auto-Esc menu watcher (user: no).

## Open questions from the 2026-12-06 review (user)

- **Does the critic cost diversity, or does diversity miss what it gains?** Critic
  runs end closer to the setpoint (B3 0.877, B3v 0.868 vs R1 0.911) with fewer pixel
  scenes in some runs. Two readings:
  (H1) energy steers the agent to scenes that differ in abstract content but less in
  pixels (wanted); (H2) energy trains the network to use more neurons for the same
  content (unwanted; kl_val should already prevent it, so H1 is more likely).
  They separate by holding one factor fixed. Write D(f, X) for the diversity of data X
  seen through encoder f at a chosen layer. H1 is a change in the data:
  D(f_base, X_critic) > D(f_base, X_nocritic) at the deep layers, measured through the
  untouched model. H2 is a change in the encoder: D(f_trained, X) > D(f_base, X) on the
  same frames X, with the pixel diversity of X unchanged. Redundancy (the same content
  on more neurons) only scales the covariance spectrum: with C -> [[C, C], [C, C]],
  tr(C) doubles and tr(C^2) quadruples, so tr(C)^2 / tr(C^2) (and the eigen-entropy) is
  unchanged. So the per-layer diversity probe (`tools/probes/layer_diversity_probe.py`)
  cannot rise from H2, only from new content: a rise in D(f_base, X_critic) is H1; a rise
  in neuron usage with flat D(f_trained, X) is H2 (the probe's neuron_spread and
  usage_overlap measure the neuron side). Checked in Bend:
  [bend_proofs/critic_diversity/](bend_proofs/critic_diversity/README.md). To do: run the
  probe both ways on B3/R1. Pixel scenes may simply not be a good enough
  diversity metric.
- **Bucket reward as an effective V curve.** Per neuron, the bucket pays when the
  distance d from the setpoint passes the threshold theta (+-2). Over a layer's neurons,
  with d spread as N(mu, sigma^2), the share is
  P(|d| > theta) = Phi((-theta - mu)/sigma) + 1 - Phi((theta - mu)/sigma):
  flat at mu = 0 (zero slope), quadratic near it with stiffness
  2 theta phi(theta/sigma) / sigma^3, saturating past theta + 2 sigma. So the bucket is
  a soft, saturating V whose knobs are the band half-width theta and the spread sigma,
  and sigma is set by drive against exhaustion (high drive, low exhaustion: wider
  spread, the gradient starts closer to the setpoint, more exploration). To do: fit
  sigma per layer from logged energies, compare the effective curve with the V, and
  sweep shapes (V, quadratic near the setpoint, the bucket's own Gaussian-CDF shape)
  and the drive/exhaustion knobs as arms.
- **Change-weighting** (`--tether-weight change`, the default since the per-token
  tether): never turned off in a per-token run. If the columns copied perfectly,
  the weighting would not matter (no error left); they do not, and held-out skill over
  all patches is negative in every run while the most-changed patches are positive.
  That fits the weighting (unchanged patches train at weight 0.1). Arm U1 (B1c with
  `--tether-weight uniform`) is queued after the first noise-floor repeat.
- **Merge the predictor's and the policy's learning rates in one RMSprop-style state.**
  sili stabilized this with the sleep work; find whether one state can hold both rates.
- **A better exploration metric.** Exploration should give general task mastery, with
  the AI choosing the task. Candidates: the user's Minecraft test world
  (`--world-template`), and scene -> action tests (show a scene, ask which actions to
  take, score them). Energy now helps generalize input prediction; the aim is that this
  also generalizes output competence, which scene compression does not measure.
- **Energy's KL prior: turn it on, and fix it (Bend: [bend_proofs/kl_duplicates/](bend_proofs/kl_duplicates/README.md)).**
  Roles (user, 2026-12-08): the setpoint error with forced fire / shut-off extinguishes
  pathological attractors and boosts never-firing neurons; the KL priors stop neurons sharing one
  activation or meaning. Separate general problems, both required. Toy evidence for the pair:
  setpoint alone lost 98% of units at lr 3e-2 where per-unit KL kept all
  ([capacity](docs/results/2026-12-08-capacity.md)), worth checking against the setpoint's job of
  boosting never-firing units (is that a dosing problem in the sim, or a real failure mode?).
  Population KL (ours) penalizes duplicate neurons whose co-firing makes the per-token count
  swing, and is blind to duplicates with balanced rates once the count is steady; per-unit
  rate KL penalizes duplicates of frequent features and is blind to balanced ones. Neither
  dominates, and neither can see duplicates that fire exactly like two co-occurring features (only
  the task gradient can). To do, in order:
  - [x] Per-unit rate KL in the torch port (`energy.py`, `unit_precision`, default 0 = the old
        behavior exactly; each neuron's running rate vs density), beside the population KL.
  - [x] Differentiable KL in the torch port (2026-12-07, PR #8 review): `kl_bernoulli`,
        `soft_active`, `population_kl`, `unit_kl` in `energy.py`, shared with the sim (the sim
        imports them, so its result is a claim about this code); the sim's "energy" arm runs
        both priors from inside EnergyDynamics. energy_hooks keeps precision 0 (dense
        pretrained sites; the old hard-count KL had no gradient, so that is the old training).
  - [x] The same in the scan energy (`energy_scan.py`, what training runs), from the shared
        functions (2026-12-08): both KLs, on by default at PRECISION_DEFAULT (`--energy-precision`),
        soft count scaled to each site's mean activity, density measured per site on its first call.
        Also on by default in energy_hooks (review: every part trains by default; opt out with 0).
  - [x] Port the differentiable KL back to sili__new: SimLeek/sili__new#60 (open; soft-count KLs,
        per-unit KL, wake 1e-2, and since 2026-12-08 the per-token setpoint error, 647d2ba). This
        repo's parity tests pass against that branch.
  - [x] `fire_wake_gradient` in ScanEnergy (training's energy), default 1e-2 (`--energy-wake`, 0 = off): a forced-fired neuron outputs a
        constant there, so the firing teaches its weights nothing. In the sim (SiLU, lr 1e-1) wake
        1e-2 made full energy the most stable arm (fvu 0.224, sd 0.010, vs 0.513, sd 0.269 without);
        at normal learning rates it changed little. Ported; next: test it on the B line.
  - [x] Setpoint vs KL bounds ([results](docs/results/2026-12-08-setpoint-vs-kl.md),
        [laws](bend_proofs/setpoint_vs_kl/README.md)). In the toy the setpoint never kept
        duplicates; pairs separate by reassignment with both units on, and the setpoint helps.
        The bound is collapse at reactivity x tokens ~ 0.3 (good codes at ~0.02-0.03), not
        dependent on decay / cost, low setpoint better.
  - [ ] Log the ratio of the setpoint error's gradient norm to the task loss's at the energy
        sites in the trainer (the transferable form of that bound), and measure the same ratio
        in the toy's viable region.
  - [x] Simulation of the stochastic claim ([results](docs/results/2026-12-06-kl-duplicates-sim.md):
        duplicates die out with a prior, 0.38-0.59 survive without; both priors best in every cell)
        (`tools/sims/kl_duplicates.py`; Bee CPU): a small sparse autoencoder on known
        independent features, planted duplicate units; arms no prior / population KL + p /
        per-unit KL / both; over seeds, the fraction of planted pairs still correlated > 0.9
        after T steps. Prediction: falls toward 0 with a prior, flat without.
  - [x] Neuron-redundancy column in the layer probe (neuron_redundancy, duplicate_share): mean and max pairwise correlation of MLP
        units across frames (usage_overlap compares frames; this compares neurons).
  - [ ] Live arms on the B line: population KL, per-unit KL, both, against none, read with
        the redundancy column, neuron_spread and the critic/diversity question.
- **energy's p and KL are off in every track A run.** The scan energy runs at p = 1 (no top-p
  ceiling) with no KL term; only the setpoint error is backpropagated. In the torch port
  (`energy.py`) kl_val = precision * KL(active share || density) is computed from a count, so it
  carries no gradient. So nothing here holds the active share at a density. Arm: p < 1 and a
  differentiable KL (soft count, e.g. a sigmoid of |h| around the threshold) in the scan energy,
  read with neuron_spread / usage_overlap next to the critic/diversity question.
- **How much energy is required.** The chunk-2 input is still dampened in every
  predictor run (change/power 0.11-0.16 vs 0.32 without the predictor): energy is
  required, the amount is open.

- **KV window: memory against decision rate (2026-12-07).** W2 (`--max-len auto`, 39,936 tokens on
  the actor's GPU) ran without OOM, but at 1.40 then 1.16 decisions/s against B1c's 2.41 then 2.30 at
  8192 (median reaction 0.66-0.79 s vs 0.38-0.40 s). A full-window decision attends over the whole
  window, so a bigger window costs time on every decision. `tools/probes/kv_bench.py` measures peak
  memory and seconds per decision per max_len on both GPUs and fits auto_max_len's `copies`
  (queued: KVB_2060, KVB_P40). For a control loop the binding limit is latency: choose the window
  by how much history the policy uses and the decision period, not by free memory. Batching
  (several frames or action samples at once) would need a sweep over (batch, max_len), with the
  vision prefill as a per-batch cost, and prefix sharing if the batch shares an observation.

## Input prediction for curiosity

Tracker (methods, status, results):
[input-prediction.md](docs/energy-controller/input-prediction.md).

- [ ] Noise floor: B1c x3 and R2 x4 (R2's first run was cut at 66 min by a false hang
      kill), queued 2026-12-06.
- [ ] U1: uniform tether weighting (above).
- [x] **Action-aware prediction (10b)** (2026-12-09, `streaming/query_slots.py`, `--query-pool`, default 2:
      query slots after each action, pooled 2 x 2, in the actor's and the trainer's stream; 60 slots
      per turn, decision time unchanged; live arms AQ x3 vs N1 x3 queued). Original note: The prediction is the average of layers 1-4's
      outputs at each patch of frame t, compared with frame t+1's input at that patch.
      Frame t's patches come before action t in the sequence, and attention is causal,
      so the prediction cannot see the action that changes the screen. Fix: per-patch
      query slots after action t: (1) re-feed frame t's patch tokens after the action
      and read the columns there (exact, ~300 tokens per turn), or (2) a downscaled
      grid of query slots (cheaper, coarser). Not frame t+1's own patches (copy).
      First tournament arm once built; also gives the critic a read position after
      the action.
- [x] Online version (`dbf2201`, `8ac244b`): PerTokenTether.step (frame t's column scored when frame t+1
      arrives) and step_slots (in the stream the slots for the previous frame open the turn, before its own
      frame, so that pair is inside one turn). Used by the per-turn learner below; online is meant to be
      the default here (user, 2026-12-09: offline methods need proof of benefit before use).

## Online run at ~0.2 s per decision (user goal, 2026-12-09)

Training done live, decision period near 0.2 s. Now (AQ, last 3,000 decisions, 2060): reaction 0.413 s =
prefill 0.150 s (new frame + query slots + text) + decode 0.261 s (19 tokens x 13.5 ms on the CUDA-graph
decoder; none forced by the grammar, 6 near-certain).
- [ ] Profile the prefill: vision tower vs language model, per frame size (5 min on the 2060 between sessions).
- [ ] Substeps per decision follow the period: STEPS 6 at 0.4 s -> 3 at 0.2 s keeps the action's time
      resolution and cuts decode to ~11 tokens (~0.15 s).
- [ ] Prefill: encode the next frame on the other GPU while the action decodes, or a smaller frame.
- [ ] Tighter action format (one token per key combination; mouse in fewer tokens): ~half the decode again;
      the biggest change (the adapters learned the current format).
- [x] **Online learning v1** (2026-12-09, `62e2f7a`): trainer `--online` (newest window every step) +
      `--lora-sync` (adapters + direct params to /dev/shm every step, epoch finals before merges); actor
      `--lora-sync` merges row blocks in the wait before each decision (>= 3 ms, stochastic rounding), so the
      decision rate holds. Run ON (= N1 + online, pairs with N1 x3) queued behind a 15-min live smoke.
      Limit: the trainer step (~11 s per 6-decision window) covers ~0.55 decisions/s of the actor's ~2.4, so
      not every decision is trained; a per-turn learner (below) is what trains each one.
      Smoke t_ONs (15 min): 0.41 s/decision (N1: 0.41-0.43), 96 packets, 1472 matrix merges; but ~1 merge
      unit per decision, so a full sweep took ~220 decisions (lag median ~11 packets), and the actor sat
      0.27 (median; max 0.49) of the learned change away from the learner: stochastic rounding's noise is a
      random walk over merges, plus one packet of lag.
- [x] **Online sync v2** (`6e654d7`): compensated rounding (each fp16 weight keeps its rounding remainder,
      +1.5 GB on the 2060, error < half an ulp for good; test: 0.505 ulp vs stochastic 14.6 after 150 small
      merges) and pacing (merge time per decision = sweep cost x decision s / packet interval, cap 5% of a
      decision). ON2_smoke (15 min): 0.418 s/decision, interval 0.433, 7480 merges, lag median 1 packet
      (max 8), drift 0.15 (max 0.19), 2060 max 5729 / 6144 MiB.
- [x] **Weight return** (`2103021`, `--weight-return` on both sides): the actor sends each merged fp16 row
      block back; the learner sets its fp32 base to W_actor - s B'A' + s (finals the actor has not merged),
      so the learner trains around the weights actually played. ONW_smoke (15 min): 7867 blocks returned,
      0 skipped, correction 1.3-2.5e-4 of |W| per step (0.13-0.35 of the learned adapter change: the fp16
      floor), ret_s ~1 s of the ~9.8 s trainer step, interval 0.418, lag median 2 (max 12), drift 0.12
      (max 0.17). L_ONW (2 h) queued after L_ON.
- [x] ~~**Stream mode**~~ (`e0b4ddc`, reverted): a worker thread merged 1M-weight blocks on its own CUDA
      stream beside the decisions, to hide the ~20 ms pre-decision merge. ONC_smoke (15 min, = ONW +
      stream): interval 0.428, reaction 0.425 (ONW 0.401), lag median 2 (max 7), drift 0.14 (max 0.19),
      the thread busy 0.17-0.19 of wall time against a 0.2 cap (3-5 ms per block where ~0.5 ms was
      expected, 4x the blocks returned). It bought no speed and likely cost some. Probable causes (not
      profiled): a second CUDA stream on one GPU interleaves rather than adds compute, the worker's Python
      contends for the GIL with the decision loop, and each returned block's d2h copy waits on the GPU.
      These hold on any single NVIDIA GPU with a Python actor, so it was deleted rather than kept as an option.
      Revisit for the C++ actor: no GIL there, and returned blocks can go through pinned async copies, which
      leaves only the GPU sharing; the merge's own GPU time is small (~3% of wall time by the sweep cost),
      so it may then pay. Profile the GPU time of merge vs decision first.
- Measured sync costs (LSB, P40 fp32 -> 2060 fp16, 187 matrices, 28.3 MB): d2h 9.5 ms, /dev/shm round
  trip 31 ms, h2d 1.1 ms (fp16); merge on the actor 153 ms per full sweep round-to-nearest, 516 ms with
  stochastic rounding (bench version), 4.4 / 14.9 ms per layer: ~8x the predicted 15-20 ms, the merge
  dominates. Unmerged adapters: +1.1 ms per token (+22 ms per 19-token decision). Round-to-nearest keeps
  0% of a 1e-4 update, stochastic 99.97%.
- [~] **Per-turn online learner** (`8ac244b`, trainer `--per-turn`; actor needs `--stream-snapshot-every`).
      One turn per step from the learner's own carried stream: turn t's forward with the graph, turn t+1's
      without (its frame, energy and state are t's targets), one backward and optimizer step. Holding t's
      graph until t+1 instead breaks on every in-place weight change between (optimizer, merge, weight
      return), so the no-grad forward of t+1 (~+33% compute) buys exactness. Critic per transition
      (RunningNorm/_EV chunk-invariant, step_one). Jumps to a newer actor snapshot when behind. PT_smoke
      (15 min, N1 config + weight return) queued; then make it the default and move AQ/N1 arms onto it.
- [ ] (original note) Per-turn online learner on the P40, always fp32 (never fp16 there: `sili_quartz/hardware.py` refuses it); the
      2060 keeps the actor (fp16 tensor cores). The learner follows the actor's stream turn by turn and
      backprops each turn when the next frame arrives (truncated, no window replay). Only the LoRA
      adapters move (user, 2026-12-09): the learner sends its LoRA tensors to the online actor, which
      applies them, and they come back; no merged-weight packets (today's WeightSync sends the merged
      weights' changed entries in fp16, ~1.5 GB per merge through disk). Rough cost 0.2-0.4 s per update:
      one update per 1-2 decisions. Sync budget, amortized by layer (and finer: per matrix, between
      decode tokens): 7.4 M LoRA params = 29.6 MB fp32, 0.93 MB per layer; predicted ~15-20 ms GPU time
      for a whole update (merge on the actor dominates), ~0.6 ms per layer; unmerged adapters would add
      ~40 ms to every decision, so merge. Merging into fp16 needs stochastic rounding (nearest keeps 0%
      of a 1e-4 update, stochastic 99.8%) plus a rolling exact resync of one layer to bound drift.
      `tools/probes/lora_sync_bench.py` measures it (LSB, queued after N1).
      Needs the online predictor above.
- [ ] KVB_P40 (2026-12-07) ran fp16 on the P40: rerun at fp32 (kv_bench now picks fp32 there).
- [ ] Curiosity rewards from the predictor: surprise (column error beyond copy) and
      learning progress (that error falling on similar scenes).
- [ ] Per-position energy neurons (state per patch and channel).

## Energy

- [ ] Energy reading to the critic only (not to the policy's context): R2 (no reading)
      beat B3 on most columns. Built: `--critic-reads energy` (the head gets the 8 groups'
      setpoint distances as input; actor without `--intero`); arm R2e queued after W1.
- [ ] `--setpoint-weights depth` vs middle (menu churn hits input-side layers), again
      once action-aware prediction lands.
- [ ] Reward shape and weight (above: bucket as an effective V), energy reward weight
      against episodic novelty.
- [ ] Energy for RL task solving (moved from TODO.md 6, detail below).

## Ways energy trains the actor

- Reward = setpoint distance reduction per turn, middle-weighted (in use).
- Reward = share of forced / shut-off neurons, the bucket (old default).
- Setpoint error injected as a closed-form gradient (`_AddGrad`), not a loss.
- Forced firing during training only (`--actor-dose=0`: the actor plays clean).
- Interoception: the reading in context (`--intero`).
- Later: energy on action tokens as virtual neurons; fan-in consolidation in sleep.

## Critics and interoception

- [x] **Fix the critic** (2026-12-09): (a) by 10b; (b) `--critic-pred`, a second head for the
      predictor's skill per turn (copy error minus the column's: 0 on a still screen), advantages
      added; (c) `rl/critic.py` WarmCritic: blended in by the kept copy's explained variance
      (0 = no say), live head replaces it only when better; (d) already in place (198 of 200 trained
      steps in R2_n4 start from an actor snapshot). Vector critic unchanged. User plan, in order: (a) action gap first (10b);
      (b) a critic that judges prediction accuracy as well as energy, two advantages
      both training the actor; (c) warm the critic up separately, keep its best
      versions, blend one in only once it beats the baseline; (d) start the trainer's
      energy from the actor's snapshots so the reading and the targets agree.
- [ ] Then 1 vs 8 vs 48 groups (B3 / B3v / B3v48) again on the fixed critic.
- [ ] Target: the critic answers the whole energy score in as few neuralese tokens as
      possible (with the neuralese-thoughts item).
- [ ] What a learned critic costs, against modules already built.
- The model alone is no critic yet (self-critic correlation ~0 vs a fitted head
  0.18-0.29).
- Interoceptive cortex: detail below.

## Controllers

Not merge-blocking; Gherkin below. Controllers were only tested on text so far.
Map each method in [1-introduction.md](docs/energy-controller/1-introduction.md) to a
controller or a controller part; Meta-SAC is an offline-trained controller (a sleep
item). (`controllers.SurpriseMeter` is now `SurenessMeter`, 7adbc3f.)

The three the user wants (2026-12-07): Plappert-like, Mirostat-like, Meta-SAC-like. Proposed
mapping onto C1-C3 (to confirm):
- **C1 = Mirostat-like.** Mirostat holds the surprise of sampled tokens at a target with an
  integral controller. C1 holds output (action) sureness, -log p of the model's own tokens, at a
  target by moving the dose. Same law, same signal.
- **C3 = Plappert-like.** Plappert et al. (2018, parameter-space noise) scale the noise σ by a
  constant factor up or down so the distance between the perturbed and the clean policy stays
  at δ: a two-sided multiplicative band rule. For energy, the dose is the noise and the measured
  distance is energy's effect on the action distribution (the clean pass of the effect meter
  against the dosed pass, KL), held in a band. C3's engagement-set tolerance band uses the
  same rule on a slower timescale; which measured quantity C3 uses (action effect or
  engagement) is the open choice, possibly both as two arms.
- **C2 = Meta-SAC-like.** SAC tunes its temperature α by a dual step toward a target entropy;
  Meta-SAC instead tunes α by a meta-gradient of a performance objective. C2's dose from input
  surprise and learning progress fits the meta form: move the dose in the direction that
  raised learning progress (the column error beyond copy falling faster). The meta-gradient
  version is offline (sleep). Online, use a finite-difference or bandit estimate of d(progress)/d(dose).

## Training methods

- [ ] reLoRA against other adapter schemes, including sili's S*A*B Hadamard + lora_2.
- [ ] Whether annealing (sleep) is needed.
- [ ] sili's optimizer state: `RowNormBand` (continual.py) matches sili's health
      metrics, but sili keeps an RMSprop-like importance state; here the LoRA adapters
      have Adam state and the merged weights none. Find sili's equivalent or a more
      amortized one. Pairs with merging the two learning rates (above).

## Evaluation methods

- The standard table (`tools/report.py`, which replaced `tools/scoreboard.py`): effective
  scenes ~, skill vs copy ▲, coverage ▲, held-out all/top ▲, deep change ▲, energy
  objective trend ▼, scroll ~, mouse ~ (▲ higher better, ▼ lower better, ~ a signal
  that does not rank runs by itself).
- Per-layer activation diversity (merge plan), then the exploration metrics above.
- Health checks from sili__new's sleep mode as probes; they belong in sleep mode once
  it exists.
- Grading recurrence (detail below).
- Personality (user, 2026-12-07): `tools/probes/trait_probe.py` gives the 240 IPIP-HEXACO items
  (public domain) and reads both what the model says (1-5, plus how much it still answers with
  a digit: language-head drift is a signal too) and what it holds (an internal "agree"
  direction from true vs false statements). Base and every checkpoint, against the repeat
  runs' noise floor. **Prediction, registered before any reading (user): curiosity-only
  training raises openness and lowers conscientiousness.**
  The first B1c reading (2026-12-07) was invalid: the chat template stripped the newline after
  `</think>`, digit mass was 0.0 and every said score was noise (f00e847 fixes it; rerun queued).
- Validity of the trait and thought readings, to put in the report beside the numbers (user,
  2026-12-07, PR #8). What each value means:
  - trait_probe: truth_said (true facts must score well above false; both near 3 = the
    format is broken), digit_mass (falls = the language head drifted, said not comparable),
    keying_r across the 24 facets (≳ 0.3 = a trait; ≈ 0 or negative = acquiescence or format),
    acquiescence (drifting = response style changed, not traits), held text_acc (≳ 0.7, ≈ 0.5 =
    that block's agree direction is noise), said vs held (diverge = report both).
  - thought_influence: kl_d_t and kl_t_d both ≈ 0 = the thought does not move the action; large =
    it does; asymmetry = narrowing vs widening, a shape, not a direction. jaccard_across ≈
    jaccard_within_D = no key change. Fraction finished and thought length (truncated or very
    short thoughts make the sample invalid).
  - Combined: a trait counts as enacted only where the trait is valid (keying_r), thoughts move
    actions (KL), and the actions go the way the thought says (below). Trait valid but no action
    effect = held in the self-model, not enacted.
- **thought_influence needs two more checks to tell in-line from opposite or perpendicular.** KL is
  a magnitude, not a direction.
  - [ ] Intent-key coding: parse the thought for named actions ("jump", "dig", "attack", "open
        inventory") and score +1 / 0 / -1 by whether those keys rise, stay or fall under T vs D.
  - [ ] Thought swap: put state A's thought on frame B. If B's actions move toward A's, the
        content does the work; if any thought gives the same shift, it is a thinking-mode effect.
  - [ ] Count empty parses (jaccard is 1.0 on two empty key sets, which looks like no effect), and
        raise K above 4 or report the spread across states.
  - Episode follow-through (replay the state with T and D and see whether the stated goal is
    reached) is the real behavioral test, later.
- Behavioral HEXACO in the report: from play, for the domains Minecraft alone shows (openness:
  novelty seeking, coverage; conscientiousness: finishing what is started, tidy inventory,
  persistence; emotionality: avoidance after damage; agreeableness only weakly). Extraversion
  and honesty-humility are not of interest for a single agent in Minecraft (user). Report the
  coverage beside the scores.
- Later (resources permitting): social deduction games (Town of Salem, Among Us style) with
  several copies of the model playing together, for the domains single-agent play cannot show
  (extraversion, honesty-humility, agreeableness), in and out of game. We can run several 0.8B
  copies but not train them all. First check whether GameScaling still writes coherent text (the
  original Qwen model may, GameScaling may have lost it); if not, wait until it can.

## Evolution selection

Not merge-blocking; Gherkin below. `decide_node.py` goes; a whole generation is ranked
and advancing or rejecting a node is a manual decision after the probe suite has run.
Also noted in [track-a-required-pieces.md](docs/energy-controller/track-a-required-pieces.md).

## Self-preservation and shutdown (user, 2026-12-07)

On 2026-12-07 the W1 agent, stuck on the death screen, reached the desktop's logout dialog and
pressed Reboot. Sessions now hold a root shutdown inhibitor (`history/tools/lineage/train_session3.sh`;
polkit 127 still grants reboot to the desktop session despite
`tools/agent_safety/50-agent-no-poweroff.rules`). Locks are a floor only: an agent that gets
smart (the HDD transformer work) achieves whatever goal it picks, around any lock. So what the
objective makes worth choosing is the actual safeguard.

- **Position: self-preservation is wanted, and it is aligned here.** "If this is clicked I may
  never turn back on" and "if this is clicked I get upgrades and fixes, and someone turns me back
  on" are different things. sili (and the user's other code) converts and updates networks
  while keeping the weights (mostly, under quantization) on the same hardware. So every
  sanctioned stop resumes the same agent, and cooperating with a shutdown *is* self-preservation.
- **Critic rule: a sanctioned stop is a pause, never terminal.** Session ends, reboots, hangs and
  in-game deaths bootstrap from the next value as if play went on (the trainer does this now,
  `examples/gamescaling_trainer.py` TD targets: no terminal handling anywhere). Keep it on
  purpose, and add a test so the critic fixes (warm-up, snapshots, two advantages) cannot
  quietly add terminal = 0. Real loss (deleted weights, broken checkpoints) is guarded outside
  training and needs no training signal for now.
- **Empowerment stays bounded to the game.** It rewards keeping options open; power-seeking is
  its known failure mode once the agent can act outside a game. Off, or game state only, for
  capable agents.
- **Curiosity should not pay for exits.** The dialog paid because it was new and unpredictable
  (noisy TV). Learning progress and action-aware prediction (10b) pay for what can be learned,
  so an exit button stops paying once understood. Also: auto-respawn or a respawn prompt, so a
  dead agent is not left with only the desktop to explore.
- **Concept monitor (later):** `tools/probes/concept_direction.py` reads text-derived concept
  directions (outside / cease / novelty / death) on replay frames. Under this position, "cease"
  on a shutdown dialog would mean the agent's picture of shutdown is wrong (not pause / upgrade /
  resume), not that it seeks it. The probe itself should work now; what 2 h of training
  probably lacks is an "upgrade / resume" idea for it to find (user), so expect novelty or
  plain shutdown readings, not that. First reading on W1 is queued (CD_W1). Once directions validate, it can become a
  report column tracked over training.
- **Open: what "self" attaches to.** The weights carry over an upgrade; the in-context memory
  restarts every session, so the agent never experiences a resume from the inside. If it comes
  to identify with its current goals or context, a fix that changes behaviour could look like
  ending to it, even with the weights intact. Goal-preservation is the harder half.
- **Three selves (user, 2026-12-08).** The player may get no concept of "I" from single-player
  Minecraft, and no model size may change that for the social part.
  - The *textual* "I" comes from pretraining. It refers to a chat persona, not to the player.
    The HEXACO self-report failed on base, before any Minecraft training, so that failure is
    size and introspection.
  - A *minimal* self (agency: the changes I cause vs the changes that happen) needs no other
    agents. Action-aware prediction (10b) and short trained thoughts that drive actions are what
    would build it, and tie the textual "I" to the body.
  - A *social* self (how I seem to others; most of HEXACO: honesty-humility, agreeableness,
    extraversion) probably needs other agents (social deduction games, above) or text about
    interaction tied to its own behaviour.
  - Probe: `tools/probes/agency_probe.py` reads agency (act vs world-caused change, with the
    action text swapped to see whether the model uses its own action) and self vs other (matched
    sentences) on replay frames. Prediction: agency weak on base and stronger after 10b; self vs
    other near the null until something ties its words to its body.

## Before merge: best RL combo at today's horizon (user, 2026-12-14)

Pick the best combo given the one-turn learner below. Energy stays on every layer (`--energy-io`
adds the input neurons; `--energy-io-side both` also the output neurons over the action choices).
Queued on Bee after the trap repeats (code 51240a5, B's recipe, T injected every 180 s):

- [ ] Reruns (2026-12-15): robonet dropped AI control after any 5 s actor gap and never returned it
      (robot_network#9 fixes it; gaps are now only logged). 15 runs played blind after the loss and are
      rerun, old dirs in Bee `~/runs/invalid_control_loss_2026-12-15/`: FX4_twitch, PG2_pred_critic,
      C1_notwitch, L_CMB2_ctx_n2, TRAP_B, TRAP_A_n2, TRAP_C_n2, TRAP_B_n2, TRAP_T0_n3, TRAP_C_n3,
      TRAP_B_n3 (blind from the start), TRAP_OUT, PG1_n3r2, TRAP_OUT_F, TRAP_OUT_T. Results built on them
      (trap report, PROBE_empower, PROBE_neighbors, PROBE_stuck's B_n2 arms, action effect) are void.
      Check after PROBE_trap_ranking and again after the reruns that the later runs still answer something.
- [ ] `TRAP_OUT*` x 3 seeds: energy on the output neurons (its forced firing is the project's twitch),
      no `twitch.py`, crossed with drive: none / frustration / tonic floor / both (`--frustration-wake`
      raises every site's dose). Question: does the output side learn from its own forced firings, with
      the setpoint error on the action choices, compared with B (`twitch.py` key twitches, input side only)?
- [ ] `PROBE_stuck`: the same two output-site arms on the simulated death screen, frozen checkpoints.
- [ ] `PROBE_empower` (queued): does empowerment through the slot tether separate stuck stretches from
      play on the trained checkpoints? On 2026-11-27 it did not (chunk tether, not action-aware, 1.9 error
      vs copy's 0.16: every screen 150-170 nats). If it does now (tether skill well above 0, stuck clearly
      below play, agreeing with `action_effect.py`): low empowerment as a stuck signal beside frustration
      and the tonic floor (user, 2026-12-14). It reads the trap itself ("nothing I try changes what I
      will see"), where frustration fades once the critic expects it. Low, not zero: menus and the death
      screen's cursor are real control. K forwards per reading, so the learner GPU every N turns, into
      drive.json as frustration and lc_scale are.
- [ ] Prediction-gated empowerment as an RL reward, the next addition after the current runs (user,
      2026-12-14): a way to long-term behaviour and out of traps through RL, not through BPTT. Needed, by
      `bend_proofs/empowered_escape`: in an L-step trap where a wrong pick undoes progress, uniform
      twitches wait >= (e m)^L picks and an explorer that keeps the actions that changed the screen waits
      <= L e^L (m = actions per effective one). The reward must be per action, local in time, and must not
      decay with visits; surprise and novelty decay in a recurring trap, the action's effect does not. So
      the question is which estimator (user, 2026-12-14), not whether. The reward per turn is the action's
      pointwise term, log p(change | state, action) / p(change | state) (the per-sample KSG term, whose
      mean over actions is the CMI). Arms after the `TRAP_OUT*` batch: the best combo so far (already
      run, the baseline) plus `--reward ...,empower` with each state arm below.
      Tried before as arm A2 / `--reward empower` (now in history/, with the chunk tether).
      Gate (user, 2026-12-15): not prediction quality. "Beats copy" was an arbitrary line; a predictor can
      be worse than copy and still rank actions right, or beat copy by predicting copy and rank nothing.
      What the trap law needs is that, within a state, the reward rates the effective actions above the
      ineffective ones. Per trap step with A actions, e effective: an explorer that keeps what its reward
      rates effective picks the right action with probability TPR / (e TPR + (A - e) FPR), against 1/A
      for uniform twitches, a gain g = TPR / (rho TPR + (1 - rho) FPR) per step (rho = e / A), g^L over the
      trap. g > 1 exactly when TPR > FPR; a perfect estimator gives g = A / e = m, the law's m^L. TPR / FPR:
      the share of effective / ineffective actions in that state whose reward is above the state's mean.
      Effective = changes the screen against a no-op from the same state (so water and hearts, which change
      anyway, do not count). Measured on counterfactual action sets, every action from the same state:
      the simulated death screen (PROBE_stuck's harness), plain and with the button highlighted, and other
      states that can be reset. The twitch floor keeps a missed right action reachable, at the uniform rate.
      Which predicted cells to count (law 5, `snr_gain`): a cell with signal b (its predicted change
      covarying with the real one) and error variance w joins the summed reward iff 2abV + b^2 V > a^2 w
      (a, V: the set's totals). A threshold far below beating copy; b <= 0 cells never count.
      Preferred form (user, 2026-12-14): from the logged history, not probes. Moments recur (any death
      screen frame is close to any other in the model, a lake view to a lake view), so other actions taken
      in nearby states, with their real next frames, are the counterfactuals; energy and twitches make that
      history varied. kNN conditional MI (KSG-style) of I(action; next-frame change | state) over a bank of
      recent turns: state = hidden state at the user turn's end, action = hidden state at the action
      tokens, next-frame change = the tether target cells (real frames, so no prediction gate needed). No
      extra forwards. Exclude neighbours within a few seconds (a stretch is near copies of itself).
      The state the neighbours are found in is the open question; one arm each (user, 2026-12-14):
      (a) a middle layer's hidden state, raw (the comparison); (b) Never Give Up / E3B style (Badia et al.
      2020, Henaff et al. 2022): a small head trained by inverse dynamics (predict the action from state
      and next state), which keeps what the agent controls and drops what it does not (water, jiggling
      hearts); (c) bisimulation (Zhang et al. 2021, deep bisimulation for control): states are close when
      they lead to the same rewards and similar next states. Not the depth-column averages: the tether
      ties them to the next input, so they are the predicted input, not the situation. Before the arms,
      one probe on the counterfactual sets above: g per state for each state arm (and the probe form,
      empowerment_check.py), and g^L for the death-screen trap. Not label purity of neighbours
      (`state_neighbors.py`, 2026-12-14): it scored whole-vector similarity against pixel-defined labels,
      not the reward, and a highlight that is a few hundred pixels of a frame, or a small sub-network that
      drives the action, does not show in it (user, 2026-12-15). Same probe, policy side: the death frame
      with and without the highlight pasted in, change in log p(click / Enter / Space). It reads outputs, so
      any sub-network that already acts on the highlight shows up. Untrained for empowerment it is only
      the baseline (user, 2026-12-15: expect nothing before an arm trains on it); rerun on the arms'
      checkpoints. Built: `history/tools/probes/trap_ranking.py`, queued as PROBE_trap_ranking after the
      `TRAP_OUT*` batch. Repeat rate (for the surprise addition
      below): on death-screen stretches (the state is known from the death text, no neighbours needed), how
      often the agent retakes an action that changed nothing earlier in the stretch, against its own action
      frequencies in that stretch drawn with replacement.
      Result (2026-12-15, docs/results/2026-12-15-trap-ranking.md): the prediction form ranks the trap's
      actions above chance on both paths at every checkpoint (g 1.4-2.1 of a 2.6 ceiling); the history form
      with similarity matching is at or below chance for every state reading, and a run's bank is too thin
      in any one trap to feed it. History parked in history/tools/probes/trap_ranking2.py to check back on
      (user 2026-12-15); the empowerment arm is the prediction form.
      Validity: a run whose estimator has g about 1 on the trap states never ran empowerment: report it as
      invalid (a no-op, the same as the base combo), never as "empowerment does not help". Log g per run.
- [ ] Surprise as an addition to the effect reward (user, 2026-12-14: effect AND surprise, not or).
      `empowered_escape` law 4: rewarding the surprise of the action just taken turns the effect-trained
      explorer's draw with replacement among the e effective actions into trying each once, at best a
      factor below 2 per trap step (2^L over L steps, against m^L for the effect term). Output energy
      during frustration already forces under-used output neurons, but over time, not per state.
      Whether the per-state version helps is open (user: curious, not sure it is useful). The repeat
      rate (offline, on the finished trap runs, before any arm: see the offline check above) says
      whether there is room. The arm comes after the empowerment state arm is chosen: that combo with
      and without `+surprise`, judged on the repeat rate and trap escape time.
- [ ] Final leave-one-out ablation of the chosen combo, the last runs before merge (user, 2026-12-14):
      the full combo, and one arm per piece with only that piece removed, 3 seeds each. A piece stays only
      if at least one probe shows a loss when it is gone: every probe in `tools/probes/` (agency,
      coverage, empowerment, interest, repertoire, trait, world model, context use, recurrence,
      self-critic, thought influence, concept direction, circuit graph, layer diversity, spectrum, energy
      site, LoRA drift, noise floor, menu share, action effect on the screen, empowerment through the slot
      tether) plus the run metrics (still-screen time, trap escape
      time, health). Nothing kept on assumption; slow (likely > 42 h), but worth it.

## Next PR: small random-init and zero-init models in a new world (user, 2026-12-20)

Order (user, 2026-12-20, PR start; branch `research/small-models-new-world`):

- Part 1, the image encoder alone:
  - [x] Bend: column-average input prediction on the image tokenizer (`bend_proofs/column_input_prediction`:
        raw-input target has no trivial minimiser, several neurons per predicted value, alpha ~1 / beta ~0
        gradient mix, change weighting, stages agree).
  - [x] Small random-init and zero-init Qwen3.5-style models, several per GPU, training in parallel; only
        the embedding / input-predicting part (`sili_quartz/vision/column_encoder.py`, 4 runs per P40).
        Acting comes with Part 2's full models.
  - [x] Download a dataset of small videos for next-input prediction (UCF-101, 64 x 64 at 10 fps,
        `tools/data/ucf101_prep.py`).
  - [x] Verify it predicts well (against copy) and gives useful information to later parts of the model
        (docs/results/2026-12-21-column-encoder.md: default uniform loss + input member ties copy, readout
        13% vs pixels' 11.5%; opt-in target weighting reaches 16.5%; orientation-selective neurons appear;
        energy's gradient kept out of Adam; zero init learns). Not checked: "object" columns deep.
  - Later parts of the series go on their own PRs based on this branch (user, 2026-12-21); this branch
    merges into main when the series is done.
- Part 2, the RL system:
  - [ ] The full small models (same two inits), several per GPU, training and acting in parallel.
  - [ ] Energy settings that need no healthy reference model (items below).
  - [ ] Craftax-Classic, maybe Craftax, with the needed changes (no extrinsic reward, no level resets).
  - [ ] Model-game pairs running in parallel.
  - [ ] Display: stitch the 64x64 screens with 1-pixel borders (OpenCV or similar), kept within the screen's
        width and height, shown with displayarray.
  - [ ] Update the launcher.
  - [ ] Fix the input predictor (items below).
- Part 3: the rest of the items in this section.

Same RL (the ENL33FN / EFX_ctl setup), different AI, different world. Goal: given a world and a body, learn
as much about the world as possible (often the same as becoming as competent as possible).

- **Model:** a much smaller Qwen3.5-style hybrid (Gated DeltaNet layers plus some full-attention layers),
  zero / random / infinitesimal init; no pretrained vision or language. Qwen 4 later, maybe.
  Consequences: full-weight training instead of LoRA (LoRA sync, weight return and the merged-weight
  checkpoints exist for the pretrained 0.8B); energy uses the self-set "mixed" setpoints (no base-model
  calibration or rates); a small discrete action head instead of the action grammar and key tokens
  (twitches become columns over the actions); the stream-state machinery carries over.
- **World:** no extrinsic reward (no score, no level wins; the trainer never read the game's reward
  anyway) and no reset on level end: one persistent world. Keep what acts on the body in the moment
  (health, hunger, thirst, temperature, battery, damage) as a new homeostatic drive, its own arm.
  Candidates, ranked for a from-scratch net (comparison in the 2026-12-20 conversation):
  1. Craftax-Classic (JAX, functional: easy to remove the reset) or Crafter (Python): 64x64 pixels or a
     symbolic view, health / food / water / energy, a no-op action (for the effect reward); the 22
     achievements as an evaluation-only competence score, never a reward.
  2. Full Craftax once Classic is learned.
  3. EVAAA (Unity, NeurIPS 2025) for the body-signal arm: satiation, hydration, temperature, damage.
  4. XLand-MiniGrid for cheap mechanism checks.
  5. Craftium (Luanti / Minetest, 3D) as the harder world later.
- **Many pairs at once:** small model + fast world -> dozens of agent-world pairs per machine; the world
  can step once per decision (no real-time pipeline, stale frames or credit lag needed); actor and learner
  probably one process stepping a batch of worlds, separate weights per agent if cheap.
- **Display:** every game on screen at once while the agents play (displayarray or OpenCV windows / a tiled
  view).
- **Launcher:** see README "Launching a session (needs a new launcher)".
- **First measurement:** random-init and zero-init nets on Crafter with the intrinsic rewards only: achievements unlocked
  (evaluation only) and next-frame prediction vs a random policy and a no-energy control.
- Thoughts (short trained thoughts) are not in the current setup; restore from
  `history/examples/gamescaling_{actor,trainer}_2026-12-20.py` if wanted.
- **Twitch fatigue never recovered without frustration (fixed 2026-12-22, user: a bug):** `Twitch.end_decision`
  scaled every column's drive by the frustration gate, so with no frustration a tired column sat at the
  shut-off threshold for good and was blocked on about half the decisions (noise), 4-5 of the 17 Craftax
  actions per decision. Now a column below 0 recharges at the base drive whatever the gate; only the charge
  toward a twitch is gated. The Minecraft runs with Twitch (ENL33*, FX*, TRAP_*) had the same behaviour.
- **Fold Twitch into the main energy (user, 2026-12-20):** a few runs to find how much of
  `sili_quartz/rl/twitch.py` can move into the model's own energy. Extend energy to the action output
  (the action head's columns as an energy site, like the other sites), and credit every forced fire as
  the agent's own action (log it with the policy's own log-probability, as Twitch does now). Frustration
  bursts then raise the main energy's drive instead of a separate twitch site. One piece per arm:
  1. Twitch as now (control).
  2. Output site in the main energy, Twitch off.
  3. 2 + frustration on the main energy.
  The rates must not be oracle numbers: Twitch's 10 twitches/min (infant active sleep) and 6 s hold
  (Minecraft log mining; the time a key the agent holds lasts before energy shuts it off, a forced
  release, not a forced hold) go. Firing-pattern candidates, each its own arm:
  - one strong fire then reset (both the main energy and Twitch now: e >= 2 -> output 2 / one ~0.5 s
    press for one step, e = 0);
  - fire at the normal rate until the energy drains back to the setpoint (no one-shot reset; untried);
  - repeated firing / a long hold (untried).
- **Drop the Minecraft-only hooks (user, 2026-12-20):** `tools/probes/menu_share.py` (the HUD test,
  `in_world`) and what uses it: the actor's `--inject-key T` chat-trap clock, `tools/behavior_stats.py`'s
  in-world filter (health card), `agency_probe.py` and `state_neighbors.py`'s frame filters, its
  `tools/report.py` entry; plus the system prompt (`MINECRAFT_RULES`, `MINECRAFT_KEYS`) and key vocabulary.
  To history once the new world's launcher replaces them; the probes need the new world's own notion of
  "in play" (or none) instead.
- **Use `energy_scan.ScanEnergy` (user, 2026-12-20), this PR and after:** the version tested in
  EnergyWrapper (same code as `energywrap/scan_energy.py`) and the only one with self-set setpoints.
  Note `ScanSite.rate_tau` is None (off) by default here: set it (1e3 tokens, bounds [0.1, 10]) and keep
  `rate_source="mixed"`. Not `energy.EnergyDynamics` / `energy_hooks.NeuronEnergy` (sili__new reference,
  older per-token path). Parts and defaults: `sili_quartz/energy/energy.py`'s docstring tables.
- **Drop the energy calibration file (user, 2026-12-20):** `--energy-calibration` (from
  `history/tools/energy_calibrate.py`, measured on the pretrained base model) sets each site's mean
  (`make_energy`'s mlp / attn / io means) and its drive_mult, decay_div and cost_mult
  (`apply_calibration`); `--energy-rates` sets per-neuron setpoints. That is per-model tuning, and a
  zero- or random-init net has no healthy reference to measure. EnergyWrapper's tested replacements
  (docs/results 2026-12-18 to 2026-12-20; ScanEnergy synced to sili_quartz d05a834):
  - site mean = the fixed activation mean E|act(z)| of the layer's activation (tolerates ~1-3x; below
    ~0.3x everything is forced), instead of a measured mean;
  - per-neuron setpoints self-set, `rate_source` "mixed" (the default), instead of a rates file;
  - default drive_mult / decay_div / cost_mult instead of calibrated ones.
  Arms, one piece each: the three replacements together (control for this PR), then each with the
  actor-critic on the activation mean (the alternative for regularly annealed nets) once sleep annealing
  is in. Check forced share, dead share and setpoints pinned at the floor or ceiling per site.
- **Actor dose as its own flag (user, 2026-12-20):** the actor starts at dose 0 and polls `RUN/dose.json`
  every 20 decisions; the trainer writes `--actor-dose` (1.0, never changes) there at each merge, so the
  only effect is energy off until the first merge (step 40). A leftover from planned dose schedules
  (1f56c84). Replace with an actor `--dose` (1.0 from the first decision) and drop the file and the
  polling. Specifically, fix the `if n % 20 == 0 and a.dose_file.exists():` branch in
  `examples/gamescaling_actor.py` (line 267 at 740e28b), the `dose = 0.0` start and
  `energy.set_dose(cost_scale=0.0, noise_scale=0.0)` before the loop, `--dose-file`, and the trainer's
  `write_atomic(run / "dose.json", ...)` at each merge with its `--actor-dose`. Also fix `sili_quartz/rl/twitch.py`'s docstring, which says the actor runs the model's energy
  at dose 0 (true only until the first merge).
- **Train the input encoder on next-input prediction (user, 2026-12-20):** the trainer keeps the vision
  tower frozen (`examples/gamescaling_trainer.py`, "no adapters or direct updates in the vision tower")
  so the predictor cannot make frames predictable by making them all look alike. A zero- or random-init
  net has to learn its encoder, so this is probably required. The target is the raw next input itself,
  not a learned embedding, so embedding every frame alike does not lower the error:
  - Image tokens: each encoder column (averaged across its layers / stages) predicts the next frame's
    input at its own x,y position (as `PerTokenTether.step_slots` does now for 2x2 cells), not the next
    token to the right. Text tokens, if any: next token to the right.
  - Several neurons per predicted value: each predicted next-input float is the average of a group of
    neurons (as `PerTokenTether`'s col_size > 1), never one neuron. One neuron per value just averages
    and becomes a copy-input neuron, wasting memory and compute; a group leaves single neurons free.
  - What a column predicts depends on how much it compresses: a 16x16x3 patch into 768 values is no
    compression (predict the patch); into 128, predict a downscaled patch; a multi-stage convolution
    predicts one downscaled image per stage. Spread the colour channels over each layer's width (R/G/B
    on channels [0,1), [1,2), [2,3) of a 3-channel layer; [0,10), [10,20), [20,30) of a 30-channel one).
    A wider, downscaled CNN may learn to average the input downscaled or interleaved; both are fine if
    the target matches.
  - Check first on small video files, encoder alone: do the first layers grow edge-orientation detectors
    (interpretability: filter visualisation, activation maximisation, oriented-grating probes)? And do deep
    columns with w, h near 1 turn into "object" neurons (predicting a region's average colour / motion)?
    Run at the sizes we pick; pick sizes that work.
  - Then mix gradients: the encoder gets alpha x its own column prediction error + beta x the error
    backpropagated from the rest of the model (actor, next-token / next-input prediction), alpha near 1,
    beta near 0, so the encoder mostly trains itself and is nudged toward what helps the actor. Either one
    backprop all the way down with the downstream gradient scaled at the encoder's output, or two models
    whose backprops feed each other, pre-mixed. alpha, beta and the compression ratio are arms.
  - Bend (`bend_proofs/`): prove what can and cannot work before building: whether the column-average
    target has trivial minimisers at each compression ratio, and which alpha / beta mixes keep the
    encoder from being pulled into a shortcut by the downstream gradient.
  Measure collapse anyway: per-dimension variance over frames, participation ratio, and copy error.
- **SelfPredictor without a fixed random projection (user, 2026-12-20):** `SelfPredictor`
  (`sili_quartz/rl/actor_objective.py`, the `progress` reward) projects each layer group's state
  (1024 wide) to 64 by a fixed random matrix, then a linear map predicts the next state. The model gets no
  gradient from it (inputs detached), but the policy is rewarded through it: changes in the ~94% of each
  group's state outside the projection earn no progress, and the agent could learn to seek change only
  where the projection looks. Arms, one piece each:
  1. no projection: predict the full group state (per-dimension standardized by running variance)
     through a rank-64 linear map; the bottleneck is learned (it keeps the predictable directions) and
     the target stays fixed, so no collapse and no fake progress;
  2. online PCA (Oja / GHA) of the state, slow; restart the ProgressMeter baseline when it moves.
  Dropped (user): a fresh random projection every step, too much randomness to learn against.
  Not a projection trained on the prediction error: it can shrink the target, and the falling error
  reads as learning progress (paid reward for collapse). Bend: extend `bend_proofs/learning_progress` to a
  moving target to check which arms can be farmed.
- **Retry full empowerment with the action-aware predictor (user, 2026-12-20):** the effect reward
  (`noop_dev`, in the winning setup) is the per-action effect term of `bend_proofs/empowered_escape`, not
  channel capacity. True state empowerment (`history/sili_quartz/rl/empowerment.py`: K probe actions from a
  state, the spread of the predicted next frames against the predictor's own error) failed as arm A2 in
  November only because its predictor (the chunk tether) could not tell actions apart (every screen
  150-170 nats). The query-slot predictor now ranks a trap's effective actions above chance
  (docs/results/2026-12-15-trap-ranking.md, g 1.4-2.1 of 2.6). Arm: empowerment through the slot predictor
  against `noop_dev` (and both together). Keep K small even though the small models make probes cheap,
  so the method carries over to large models without much cost; K is an arm (e.g. 2 / 4 / 8), reported
  with its cost per decision.

## Later: sparser column neurons (user, 2026-12-21: record, explore later)

The column encoder's single neurons are always on: on the batch-4 checkpoint a group's 4 neurons are
anti-correlated (-0.21 to -0.30), 3-5x the target's scale, and cancel into the average; only 6-12% of block
outputs or MLP hidden units are near zero (docs/results/2026-12-21-column-encoder.md section 7). Levers, one
arm each:

- [ ] energy's KL density lower (0.1-0.2) instead of DENSITY_RANGE's ceiling 0.8 (no reference model)
- [ ] columns read from the MLP hidden units (which energy gates) instead of the residual stream, as
      PerTokenTether's `model=` option does

## Later, in sili: energy step speed (user, 2026-12-20)

- [ ] Profile and speed up energy's step in sili's CUDA engine, not in torch (sili is the repo made for
      kernels). Torch numbers on the P40 (column encoder, batch 16): no energy 107 ms/step, energy in Adam
      199, energy outside Adam with two backwards 266, with the paired backward 283
      (bend_proofs/one_backward_energy). Candidates: energy's per-site small ops around the scan (~92 ms
      in torch, unprofiled), and a fused two-cotangent backward that reads each weight and saved
      activation once for both channels (same arithmetic as two backwards; saves traffic and launches).

## Later: linting (user, 2026-12-09 review; deferred 2026-12-20 behind getting RL working reliably)

- [ ] Names, not acronyms, for variables (`sp_g` -> `setpoint_grad`, `hs` -> `hidden_states`, ...); known
      acronyms stay (`kl`). Add linting to the repo (ruff config, as sili__new has; there is none today)
      with an acronym-variable check that allows `kl`. After the small-model RL PR.

## Later PR: longer time horizons (user, 2026-12-14)

The learner today (`gamescaling_trainer.py`, `--per-turn`) backpropagates through one turn (K+1 with
`--credit-lag`): earlier context, both the attention KV and the linear-attention layers' recurrent state,
is a detached snapshot. Credit for an action reaches earlier turns only through the critic's one-step
bootstrap. So "frustrated, twitched Tab, then escaped" trains only the last turn, not the lead-up.

To try:
- [ ] e-BPTT onto the recurrent state: top-k synapse credit carried across turns at fixed memory, kept
      as long as the eligibility lasts (torch version exists for the Titans/memory models, PR #4; not
      wired into GameScaling).
- [ ] Backprop through the context: hold the last N turns' graphs (memory grows with N); a baseline for
      e-BPTT.
- [ ] Probe/learner for horizon and complexity: how far ahead the policy plans, whether it prefers
      long-term over short-term payoff, and model complexity. Have: `context_use_probe.py` (how far back
      input influences the action), `self_critic_probe.py --horizon` (critic return over N turns),
      `recurrence_probe.py`. Missing: forward horizon, i.e. which delay of payoff the policy's choices
      follow (e.g. action preference vs. delayed-reward offsets), and a complexity measure tied to it.

## Intention carriers

Short thoughts, Qwen3.5's own recurrent state, a longer KV window, a slower decision
model, then neuralese thoughts. Detail below (moved from TODO.md).

## After the merge: agreed Gherkin

```gherkin
Feature: Evolution selection                                                # comments 21, 32
  Scenario: Selection over a whole generation, decided by hand
    When decide_node.py is deleted
    And selection ranks a whole generation (not only one parent's children)
    Then advancing or rejecting a node is a manual decision after the probe suite ran

Feature: Controllers in the tree                                            # comments 2-7
  Scenario: Energy runs test controllers
    When the trainer's --dose accepts the controllers in controllers.py
    Then these 3 energy controllers run as tournament arms against fixed:33, each on the
         winning B-line energy setup:
         C1 the dose from output (action) sureness, Mirostat-style: integral control toward
            a target -log p of the model's own tokens (the P1b controller from the text loop test)
         C2 the dose from input surprise and learning progress: the per-patch column error
            beyond copy, and how fast it falls
         C3 the tolerance band around the setpoint set from engagement (the curiosity reward
            level or the critic's TD-error size), two-sided, on a slower timescale
    And the actor cannot set any of them (no wireheading)
  Scenario: The controller test protocol
    Then each controller run reports: the first hour, a 10-minute stuck period, a 10-minute
         forgetting test (robonet opens a menu and a sub-menu automatically), and the last 40 minutes
    And this protocol applies to the controller runs only: being stuck and forgetting
        over long training are what the controllers are meant to help with
  Scenario: Map the prior methods to controllers
    Then each method listed in 1-introduction.md is mapped to a controller or a controller part
         (some, like a critic with energy state, combine with others)
    And Meta-SAC is noted as an offline-trained controller (a sleep-phase item)
  Scenario: Health checks as probes
    When sili__new's sleep-mode health checks are added as probes
    Then a note says they belong in sleep mode once it exists (TODO item after RL is tested)
```

# Detail moved from TODO.md (2026-12-06)

## 2d. Minimal energy controller (before sleep, user 2026-11-22)
Write-up in paper order: [docs/energy-controller/](docs/energy-controller/README.md).
Track A environment (2026-11-25): Minecraft 1.20.1 + Forge on the sandbox
(Prism Launcher), driven through robonet on localhost (robot_network PR #5:
bridge actions, headless monitor, key blocklist, kill switch);
`history/tools/minecraft.py` stops, seed-resets and relaunches the world. Steps
A.1, A.2, A.2b, A.4 done; A.5 needs the relaunch watchdog. See
[2-methodology.md](docs/energy-controller/2-methodology.md) section 2.5.
Part 1, introduction and related work, is a first pass (2026-11-23).
A fixed energy dose is wrong most of the time: raise it to try new things and
to learn new things, lower it to focus and get accurate output. Build the
smallest controller that sets the dose, working before 3 and 4.
- **Signals measured so far** ([energy vs loops](docs/results/2026-11-22-energy-vs-loops.md)):
  - repetition / low surprise: energy switches off 2 to 13x more neurons on a
    loop than on real text, a free "bored" signal → raise the dose;
  - high surprise / incoherence → lower it;
  - an external reward present → lower it (energy RL added nothing on
    dense-reward MQAR);
  - amortized health: dormant fraction, rank collapse, branching ratio
    (`BranchingRatioTracker` can already set energy's density per call) →
    raise it while learning.
- **First test:** the loop test with a surprise-targeting dose, against fixed
  doses and against Mirostat (Basu et al., ICLR 2021), which targets surprise
  through token temperature: the strongest temperature-style baseline.
- **Then:** the collapse loop (2c) with the controller in place of a fixed cost.
- **Why a controller, from the collapse sweep (user, 2026-11-23,
  [site sweep](docs/results/2026-11-23-collapse-site-sweep.md)):**
  - With no outside data, greedy + MLP/attention energy at a fixed dose holds test
    perplexity at 75 → 78.5 from g5 to g10 (4/4 seeds), against greedy's 2025
    and matched noise's 2294. It does this with almost no tuning. The plateau
    is the signal: energy is useful while awake, especially when outside
    training data is not available.
  - Its free-running output stays loopy (distinct-3 0.086). The reading: low
    complexity is energy's "comfortable" phase before learning. That phase
    should end *within one training run*, not over generations, and a fixed
    dose cannot end it. That is what the controller is for.
  - The training loss falls to 0.008 at a fixed dose, against greedy's 0.074.
    Energy should keep a noise floor; lowering that floor once the model
    predicts well enough should let it learn more.
- **Scope:** a controller for practically all neurons, not just the MLP and
  attention sites. Open: how much of it is a simple program and how much an
  AI (learned, e.g. the actor-critic idea).
- **Where it should matter most:**
  - RL with very sparse rewards;
  - stuck training even with next-input prediction. energy_rl was designed to
    break stable attractors and zero-init deadlocks (all-zero RNN synapses with
    all flow into one line trained once energy was on).
- **Test within one run:** the controller should take free distinct-3 up
  during a run while keeping the plateau, against the fixed dose.
- **When this lands, check whether 6 (energy for RL task solving) belongs
  inside it.** Note the two are different "energies": 2c/2d is sili's
  per-neuron homeostatic energy; the Energy-Based Reasoners paper means a
  learned scalar over reasoning states, minimized by looping. That scalar may
  still be a useful signal for the controller (converged → focus).

- **Track A: tether the state to its input (user, 2026-11-27).** Hypothesis:
  something has to keep the model tied to its input (the world), as cortical
  columns do. GameScaling's own training had no prediction loss: behaviour
  cloning on assistant tokens, all weights trained (arXiv 2610.28698 §3).
  Its tie to the world was the label stream: human actions, or VPT-style
  inverse-dynamics labels that saw later frames (which subsets it used is not
  stated), plus ~6 % post-hoc rationales written with the action visible.
  RL drops that tie. Cloning coherent play means the weights carry an
  implicit world model (actions with high MI with the game); our objectives
  (MI between internal projections, entropy floor, energy) do not require
  that coherence, so nothing defends it. Variants, as arms:
  - Not an arm: KL to a frozen copy of the untouched policy. That is the
    behaviour-cloning target itself, an oracle (user, 2026-11-27).
  - `--tether head`: the centre state after acting on frame t predicts frame
    t+1's mean image-token input (detached) through a linear readout;
    representation loss only, never a reward, so pausing is not paid for.
  - `--tether col`: neural columns, no readout: the state's neurons in
    columns of 8, each column's average matches one value of the input
    (reduced from 1024 to 128 values by a fixed random orthogonal projection,
    since the state is no wider than the input here). A column of one neuron
    would only copy the input (user).
  - `--tether chunks` (user): columns across depth, no extra width. Layers in
    chunks of 4; per dimension, the average of a chunk's layer outputs after
    acting must match the chunk's input at the next frame, so each layer can
    correct the average and the signal is re-anchored every 4 layers instead
    of having to survive the whole depth (72+ layers in larger models).
  - Output side (user): the output neurons decide the output, as the input is
    the input; the last chunk's layers average to it (`--tether-out`: at each
    emitted action token, the last 4 layers' average matches that token's
    embedding, the head being tied). Later variant: the whole depth average
    *is* the output. It replaces the pretrained readout, so it needs a gradual
    hand-over from the final layer, not a switch.
  - Removed (user, 2026-11-27): the action-entropy guard. The right entropy
    depends on the moment (low while chopping wood, high for quick actions),
    and the penalty trained the output to be random, mostly in the mouse
    digits. Energy keeps neurons in a useful band; the averaging keeps a few
    forced or exhausted neurons from changing what the model does.
  - Full setup (user): chunk tether + energy on MLP/attention/input/output
    with the dual dose + PR guard + input-share band
    (`--health pr+in`: below its floor the dose is scaled down, so energy's
    waking "dreaming" cannot drown out the input) + amortized row-norm band
    (`--renorm`) + Adam reset at merges. The freeze-gated sleep phase is TODO 3.
  - Energy self-maintenance instead of a loss: energy on input-driven state
    holding its setpoint has to anticipate the input. The energy-only arm
    (Eio_fixed1g) tests this; scored by the probe below.
  - Later: columns on the Gated DeltaNet recurrent state (16 heads x 128 x 128
    per layer, much wider than the input): column means of the state match
    the input. Needs the state at each turn boundary, which the fused kernel
    does not return.
  - Short trained thoughts (user, 2026-11-27): a goal of 5-8 tokens
    ("I must get wood." -> "have wood, crafting table") carried in context and
    trained with the RL policy. That costs ~50-100 ms per decision, not the
    1-2 s of the base model's 50-200-token rationales, and gives the policy a
    persistent intent. **The thought length is a knob to test** (user: 5-8
    tokens, "maybe a few more"): sweep it, e.g. 8 / 16 / 32 tokens, and report
    worst-case regret across the range rather than one tuned value.
    First: `tools/probes/thought_influence.py` measures whether the
    base model's thoughts change its actions at all.
  - Keeping the output repertoire under RL (user, 2026-11-27; A2c collapsed to
    one key): Clip-Cov / KL-Cov built (`--cov`). Next ideas, all knowing the
    action tokens:
    - energy on tokens as virtual neurons: each action token has an energy
      state, with feedback when it is used too much or too little. Needs a
      per-token set point (the site-mean set point silences above-mean units at
      equilibrium);
    - sleep-phase fan-in consolidation: for each output token, trace and
      strengthen the path that can trigger it back through the network
      (possibly a computed fan-in), then make it coherent with the rest of the
      model during sleep, so every token stays reachable. The fan-ins must be
      **exclusive** (user): strengthening one token's path must not raise the
      others, so tokens stay mutually exclusive. Measure how much each token's
      fan-in overlaps the other tokens' (and the shared non-token neurons'),
      and consolidate the exclusive part. Related: lateral inhibition, and the
      channel-orthogonality penalty from sili_peridot's rank control.
  - Every arm is scored by `tools/probes/world_model_probe.py`: ridge from the
    trained state to the untouched model's next-frame input on one fixed
    reference replay, against copy and current-frame baselines.

## 6. Energy for RL task solving
Get energy working for RL task solving too. Reading: "Energy-Based Reasoners:
Your Recurrent Reasoner Should Be an Energy-Based Model" (Chen, Gladstone, Li,
Ji, Du; arXiv 2611.08977). Its "energy" is a learned scalar over latent
reasoning states, not sili's neuron energy: see 2d, which may absorb this.

## Track A: intention carriers (from 2026-11-28/29)

The agent decides every ~0.36 s and carries almost no intention to the next
decision (steady-LB runs: median 1 decision; a log needs ~8). Candidates,
tested on the drive generation's overall winner plus the SVD-outlier drives,
and in combination where they are not mutually exclusive:
1. Short thoughts kept in the stream (`--think-tokens`, the length knob;
   actor side built, trainer side in progress).
2. Qwen3.5's own recurrent state (18 Gated DeltaNet layers, already carried
   across every decision by the streaming actor): train it, by starting each
   trainer window from the actor's saved state (as with energy snapshots) and
   then credit across windows.
3. A longer KV window for the 6 full-attention layers (streaming already).
4. A slower decision model, updated less often (also trained by backprop),
   added into a block's output of the fast model: the hippocampus idea at a
   smaller scale and rate.

Status 2026-11-30: 1 built (actor + trainer); 2 built (`--stream-snapshot-every`,
`--stream-state`; the window replays the actor's exact stream, logp match 1e-4,
including its per-decision KV trimming); 3 built (`--kv-turns`, meaningful
only with 2); 4 not built (a new trained module: after this branch).

Right after this branch, with 4: **neuralese thoughts.** A thought like "I am
still underwater" costs 4-5 vocabulary tokens; a continuous "token" (feed
the last hidden state back as the next input embedding, as in Coconut-style
latent reasoning, instead of sampling a word) could carry it in one step and
hold more than the vocabulary can say. Costs: no sampled token, so no PPO
ratio on it (train through the window by backprop instead, which
`--stream-state` windows already allow), and not human-readable (keep a
probe that decodes it to the nearest words for inspection).

Queue 26 (about 24 h): passing set {curio+episodic (overall winner, PC1),
rnd_int (PC3 outlier), curio (runner-up)} x {thoughts, state, state + long KV,
thoughts + state + long KV}; Root_g is the probe's control (`svd_select.py
--min-healthy 0.8`). Before it, in order:
- [ ] recurrence probe, minimal working (below: 1-3)
- [ ] repertoire probe with thought support (thinking nodes evaluated as they play)
- [ ] 10-min live smoke: actor thoughts + snapshots + long KV, trainer
      `--stream-state` (latency added, snapshot copy cost, disk ring)
- [ ] queue 26 script, smoke-gated, auto-start

### Grading recurrence (`tools/probes/recurrence_probe.py`, to build)

Offline replay of a run's frames through a checkpoint on the streaming policy,
on the trained checkpoint and the base (control):
1. State response vs input change: per-decision state change against frame
   change (correlation), and coherence on static vs changing screens. Zero
   correlation (ignores input) and a state that only copies the latest frame
   are failures. On predictable input, stability should depend on energy:
   low energy keeps the state (and the agent) there, high energy should
   drift and escape (boredom). The policy acts for the dose it was trained
   at, so the probe replays at that dose only: read static-screen state drift
   as a build-up before the agent leaves (with the dark-room dwell metric),
   not as a dependence on dose.
2. Surprise on spliced transitions (violation of expectation; IntPhys, PLATO):
   state jump and prediction error on never-recorded cuts between two streams
   vs on recorded transitions. A gap is a candidate surprise signal.
3. State swap / reset mid-replay: should give surprise (as in 2) and change
   the next actions (the policy uses the state, not just carries it).
4. Lag decoding: linear probes for the action / frame features k decisions
   back (memory capacity curve).
5. Perturbation decay: timescale of a one-off state nudge (a log needs ~8).
1-3 gate the recurrence checks; 4-5 are diagnostics.


## Input prediction must work (user 2026-12-01: "things are on fire")

Plan, method tracker (micro-todo) and results:
[docs/energy-controller/input-prediction.md](docs/energy-controller/input-prediction.md).
Runs go through `tools/run_queue.py` (priority queue, `~/runs/queue.json` on Bee).

Curiosity needs a working next-input predictor, and the other RL needs
curiosity. Found 2026-12-01 (raw numbers in the results doc for this):
- The chunk tether predicted one global vector (mean next-frame input) from
  the last action token; it never reached copy in any run or diagnostic.
  The intended design is 1x1 x depth columns: per image token, the chunk's
  layer average predicts that token's chunk input on the next frame.
  Rebuilt as `--tether tokens` (PerTokenTether, d33de57).
- At lr 1e-3 with energy off, the tether trained the vision tower to make
  every frame alike (copy MSE -> 0): a target produced by trained weights is
  a training setup error. Energy on the input neurons (`--energy-io`)
  prevented it over 132 steps; `--freeze-visual` is the standard guard.
- The runs' lr (5e-5 for ~600 steps) barely moves the adapters; Adam makes
  the clip irrelevant to step size.
- Next: per-token tether arms (energy-io vs frozen vision), then a separate
  learning rate / adapters for the predictor, then back into the curiosity
  runs.
- **Energy per spatial neuron (user):** each image token's outputs should be
  energy neurons in their own right (state per position and channel), as
  nature has no weight sharing across the sensor. Today one energy state per
  channel runs across all tokens. Per-position state would make every part
  of the sensor train, and deeper tokens learn objects spanning several
  patches. Lower priority than the per-token tether.

## Interoceptive cortex (after this PR merges and the recurrent-state carriers)

The actor cannot see its own energy state, so it cannot act to fix it. Feed
it in like the game: a small image (or a few tokens) in the context each
decision, built from the energy accumulators of every layer energy touches,
downscaled (per layer: per-block mean / max of the drive, fire share, the
amortized health metrics), plus the scalar level when the dose varies.
Name: interoceptive cortex (closest to the chemical-sensing thalamus ->
insula -> prefrontal path). The name suggests other inputs for the same
channel: GPU temperature and power, surprise / learning rate, sleep pressure,
trainer loss, frame age.
- It is effectively a critic input: higher resolution helps, with diminishing
  returns; measure how coarse it can be (1 value per layer, per 8x8 block,
  ...) against cost in tokens and latency before picking a size.
- Energy's effect can be switched off while its accumulation keeps running
  for this input; likely better for performance, since the actor would be
  trained with the interoceptive input on.
- Pairs with the homeostasis backlog item (varying dose): the dose controller
  and the actor then both see the same internal state.

## Review notes of 2026-12-01 (detail)

Collected from the user's first pass over the energy-controller PR, grouped and
ordered. Pick this up from a fresh context: each item says what to do and why.

### 1. Energy as the RL signal, with a critic (next main direction)

Finding: in track A, energy (the fast scan version) was never using its setpoint
or the backprop error toward it; `energy_drive` rewarded the share of forced or
shut-off neurons. The setpoint error is a required part of energy (now
`--energy-reactivity`, default 1e-4 per the A8 sweep).

1. **Reward = energy setpoint distance.** The RL reward is the (negative) average
   distance of energy neurons from their setpoint, weighted toward the inner
   layers that respond to the most abstract concepts rather than direct input.
   `energy_drive` becomes that setpoint distance, not the forced/shut share.
   **Built:** `--energy-reward setpoint --setpoint-weights middle|depth|uniform`
   (trace_mode "setpoint": per position, mean |energy - setpoint|; every layer's
   MLP and attention sites, a sine bump on the middle layers by default; the
   reward is its reduction from frame to frame with the per-position baseline,
   i.e. -distance up to that baseline). Default stays `share` for old nodes.
2. **Interoception as input (the critic).** Downscale the energy states (per
   layer, per token) to a small set of tokens and put them in the context,
   last, since they update continually, together with one token holding the
   all-at-setpoint value ("this is the top score"). The model then sees its own
   health and the target. This is the interoceptive cortex item from the TODO,
   now as the critic for energy curiosity RL.
   **Built (v1):** actor `--intero [--intero-dose X]`: after each frame the model
   reads `energy 0.42 0.31 ... best 0.00` (each group of 3 layers' mean distance
   from the setpoint, then the all-at-setpoint top score), last in the turn; with
   `--intero-dose` energy accumulates at that dose with its effects off (outputs
   unchanged). The actor logs `intero_text`; the trainer renders it back.
   Trainer `--critic [--critic-gamma 0.9]`: a value head on the user turn's last
   hidden state (detached from the model), advantage = r + gamma V' - V. Text
   tokens now; soft energy tokens (downscaled energy images as embeddings) later.
   **Critic context (user):** a proper critic gets the state (frames, actions,
   energy reading) and the scale's two ends, and predicts the future score. The
   reading is now `energy ... (best 0.00, worst 3.00)` (3 = the farthest an energy
   can be from its setpoint). The value head (`--critic`) is a conventional TD(0)
   V(s) on that state. The self-critic probe asks for the expected score of the
   next turns (0 best ... 9 worst, expected digit) and scores it, and a fitted
   head, against the return (mean distance over the next 3 turns).
   **Target (user): the critic answers the whole energy score in as few neuralese
   (continuous) tokens as possible.** Step one, built: `--critic-kind vector`, the
   head predicts the whole energy reading (8 layer groups) as one continuous output,
   TD per group (a general value function / successor features), advantage = minus
   the middle-weighted mean TD error; arm B3v. The full version (the model emitting
   and reading k latent tokens for the predicted energy state) goes with the
   neuralese-thoughts item. Higher-resolution critics learn better (user; cf. Hybrid
   Reward Architecture, van Seijen et al. 2017, and distributional RL, Bellemare et al.
   2017 / Dabney et al. 2018): `--critic-groups 8|24|48`, sweep 1 (B3) / 8 (B3v) / 48
   (B3v48).
   **Critic path (user, 2026-12-03):** the critics trained while the predictor could not see
   the action (10b), so check the critic has a path to be useful: V(s) reads the state before
   the action (right for a state value); an action-value Q(s, a), or a critic that benefits
   from action-aware prediction, needs a read position after the action (the 10b query slots).
   First self-critic result: the model as its own critic correlates ~0.10 (base) / ~0.0 (B3)
   with the return; a fitted value head 0.18-0.29: the head is needed for now.
   **Curves (user):** the share reward is the old drive with a bucket curve (0 inside the band,
   a penalty only once energy forces or shuts a neuron); the setpoint distance is the same drive
   with a V curve. The bucket gives no gradient inside the band, so once the network manages
   its own energy, learning stops: B1c's lead (share reward) is on a curve we cannot keep. Arms:
   KL-style and smooth curves (e.g. quadratic near the setpoint).
   **The critic should help (user: the mammalian brain has one), so check:**
   (1) measurement: nothing scored measures what a critic improves (how well the policy
   optimizes the energy objective); add an energy-objective trend column (per-turn drive the
   trainer logs, first vs last fifth, lower better); (2) the critic's input and target disagree:
   the reading in context is the actor's live energy, the reward and vector targets come from
   the trainer's energy restarted from rest every window (hence the per-position baseline):
   start the trainer's energy from the actor's own snapshots (the intero runs accumulate
   energy); (3) no warm-up: the TD error replaces the baseline from step 1, while the critic
   is untrained, in ~450-step runs: pretrain the critic or blend it in once its loss beats the
   baseline; (4) the action gap (10b).
   **First energy-objective trend (scoreboard, setpoint distance, first -> last fifth):** R1 (B3
   without the critic) 1.24 -> 0.911; B3 1.27 -> 0.877; B3v 1.26 -> 0.868; B3v48 1.25 -> 0.889:
   the critics end closer to the setpoint (one run each). On the bucket reward, B1 (stuck in
   the pause menu) improved its energy most (0.044 -> 0.017) while diversity fell to 9 scenes:
   the dark room satisfies a bucket. Energy should help diversify learning; read this column
   next to effective scenes.
   **Critic plan (user, 2026-12-03), in order:** (a) the action gap (10b) first; (b) a critic
   that judges prediction accuracy as well as energy management: two advantages, both training
   the actor (empowerment and other drives can add advantages from it later); (c) warm the
   critic up separately, keep the best-trained critic versions, and blend one in only once it
   beats the baseline; (d) start the trainer's energy from the actor's snapshots so the reading
   and the targets agree.
   **To measure first (user):** can the model itself be the critic? Given "best
   0.00, yours 0.42", does its own judgment (e.g. log p of "better" vs "worse")
   track the next turns' setpoint-distance change? If so, no value head needed.
3. **Built: `--split-layers`** (with `--lr-tether`): the tethered chunks' layers get
   only the tether + energy setpoint gradients, every other parameter only the
   policy's. **Split the backprop for now** (different layers): the predictor (input-side
   columns) gets the prediction error plus its energy setpoint distance; the
   actor gets a critic advantage from the input energy setpoint distance plus
   the weighted average setpoint distance.
4. **Check what a learned critic costs** (value head / advantage for online
   training): it may be simpler than modules already built.

5b. **Controller sets the dose (or the tolerated setpoint distance) from engagement,
   with the setpoint error active (user 2026-12-01).** Today the dose follows the PR
   health floor (dual lambda) or stays fixed. The actor must not set the setpoint
   (wireheading); a controller it cannot choose can set, within bounds and on a slower
   timescale, (a) the dose from the predictor's learning progress, (b) the tolerance
   band around the setpoint from engagement (curiosity reward level or the critic's TD
   error magnitude), two-sided, or (c) the dose from the setpoint distance itself
   (simplest, most gameable). Tournament arm after the B line.
   **Two signals, not one (user):** `controllers.SurpriseMeter` is the running mean of
   -log p of the model's own sampled tokens: output uncertainty, not surprise. Input
   surprise is the per-patch column error beyond copy (PerTokenTether), and learning
   progress is that error falling. The dose controller reads input surprise / progress;
   output uncertainty stays a separate meter. Rename SurpriseMeter (e.g.
   OutputUncertaintyMeter) in the cleanup pass.
   **The controllers were only tested on text** (track P loop test, 2026-11-26, one
   seed, output-uncertainty "surprise"); in the Minecraft tree the dose was the PR dual
   or fixed:33. Tournament arms, each against fixed:33, on the winning B-line energy
   setup: C1 P1b-style on output uncertainty (wire the controllers into `--dose`), C2
   dose from input surprise / learning progress, C3 engagement-set tolerance band
   (two-sided), C4 dose from the setpoint distance. Build and queue after the B line.

### 2. Input prediction

5. **Queued: A10** (A8b predictor at lr 5e-5, tether only, 4 h, after B3).
   **Prove it learns at the low learning rate too**, with no competing RL (or RL
   that only sees input-region health): if the fast version (lr 1e-3) learns, the
   slow one should eventually, and if the actor RL is not contradictory the two
   optimizers can merge (faster, one state).
6. **The first live run (B1) played nothing**: a robonet liveness exit during
   startup, not the predictor (fixed: robot_network PR #7, actor waits 180 s).
   Rerun queued. If a run looks idle, check whether the predictor drowns the
   usual input and logic.
7. **Done (comments):** OFFLINE marked at the tethers' stored-window pairings, with
   line-before comments for the token indexing; online versions get their own names.
   **Offline vs online.** The per-token tether trains on a stored window
   (`cur_idx` / `nxt_idx` pair frame t with t+1 inside the replayed history).
   Live training needs an online version: store the prediction, backprop it
   when the next frame arrives, run again. Name offline and online methods
   differently, and note this at each offline pairing.
8. **Done (comment at the norm switch).** **Standardization was not what the user expected.** The 1x1 columns are meant
   as plain averages compared with the input; the bank z-scoring
   (`--tether-norm bank`) was inherited. Raw is now what runs
   (`--tether-norm none`); document it plainly.
9. **Comments for the multi-dimensional indexing** (image tokens by chunk, turns,
   frames): explanatory comments on the line before the code, not trailing.
10. **Done (docstring; now in history).** `InputTether`'s docstring describes the projected-column version; update it.
    The non-projected version may have worked better: check.

10b. **The prediction is read before the action that causes it (user 2026-12-01).** The
    context is [frame t][action t][frame t+1]: frame t+1 is the target, with frame t and
    action t as context, and action t+1 affects frame t+2. But the 1x1 columns are read on
    frame t's patch tokens, which come before action t, so pressing Esc (or turning,
    jumping) gives the predictor no way to expect the menu. Suspected cheap win: once a menu
    is up the screen is static and trivially predicted. The prediction belongs after action
    t and before frame t+1, where there are no per-patch positions today. Fix: per-patch
    query slots there: (1) re-feed frame t's patch tokens after action t and read the columns
    on them (exact, ~300 tokens per turn), or (2) a downscaled grid of query slots (e.g.
    6x11) predicting pooled patches (cheaper, coarser; fits the neuralese direction).
    Not: predicting at frame t+1's own patches (they contain frame t+1 already: copy, not
    prediction). Tournament arm once built.
    B3v (vector critic) opened and closed the inventory more over the run (E per action
    0.08 -> 0.2): menu flips give a guaranteed big frame change (episodic novelty), and
    the predictor gets easy static menu frames. Menu churn mostly hits the input-side
    layers, so weighting the energy reward toward deeper layers should pay it less (user):
    arm `--setpoint-weights depth` vs middle, after the current queue, and again once the
    action-aware prediction (above) lands.

### 3. Cleanup before merge

11. **Done (history/sili_quartz/history/):** predictive_info.py (gaussian_bc, pointwise_mi,
    PredictiveInfo) and global_tethers.py (InputTether, ChunkTether), still
    importable for old arms. OutputTether marked UNPROVEN in place.
    **History folder for methods that lost the tournament.** The mutual-
    information machinery in `actor_objective.py` (PredictiveInfo,
    gaussian_bc, pointwise_mi, ...) and other losers move to a searchable
    history folder, out of the working code.
12. **Mark unproven methods** (e.g. the output tether: could be useful, not shown)
    as unproven, then keep or move them deliberately.
13. Comment style as in 9 throughout the touched modules.

### 4. Optimizer state (sili)

14. `RowNormBand` (continual.py) seems to match sili's health metrics, but sili's
    optimizer keeps an RMSprop-like state (importance). Here the LoRA adapters
    have Adam state and the merged weights none. Find sili's equivalent, or a
    more amortized version, for the weights.

### 5. robonet

15. Merged (PR #6). The pyautogui failsafe is already off (`FAILSAFE = False`);
    keep it off: an AI can trigger it, and the recorded emergency stop covers the
    rare case. Priority on the training machine: robonet works > the AI cannot
    get stuck and train stuck > emergency stop.

### Order (as of 2026-12-01)

1. B1 rerun (queued) and its probe/eval.
2. Item 1 (setpoint-distance reward, then interoceptive tokens + critic), with 3
   as the interim backprop split.
3. Item 5 (low-lr learnability, then merge the optimizers).
4. Items 7-10 alongside, then the cleanup (11-13) before the merge.
5. Item 14 when porting to sili.
