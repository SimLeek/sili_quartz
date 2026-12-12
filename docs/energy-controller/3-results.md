# 3. Results (preliminary, 2026-12-06)

Track A (reward-free Minecraft through robonet), from the input-prediction rebuild
(2026-12-01) to the end of the B line and its reverse ablations (2026-12-05). One
2-hour run per arm: the noise floor (B1c x3, R2 x4) is queued, and every gap below
is a lead until it is measured. Methods and their status:
[input-prediction.md](input-prediction.md); open work:
[TODO_intrinsic_rl.md](../../TODO_intrinsic_rl.md).

## 3.1 Setup

All runs start from GameScaling-0.8B (Qwen3.5: 24 layers, 18 Gated DeltaNet + 6 full
attention, d_model 1024), play live for 2 h at a fixed energy dose (fixed:33 in
training, the actor plays clean), with the vision tower frozen. The trainer replays
the actor's stream in windows.

- **Predictor:** 1x1 x depth columns. For each image patch, the average of layers
  1-4's outputs at that patch on frame t predicts the layer-1 input at the same patch
  on frame t+1, compared raw, with copy (the frame t input) as the baseline. Own
  learning rate 1e-4, preconditioned by the policy Adam's second moment.
- **Energy:** per-site, per-neuron scan energy (fire / shut-off at +-2), with its
  setpoint error injected as a gradient (1e-5 live).
- **Rewards:** energy plus episodic novelty. Energy is either the bucket (share of
  neurons forced or shut off) or the setpoint distance (mean distance from the
  setpoint, weighted toward the middle layers).
- **Critic:** a value head (TD(0)) on the turn's last hidden state, detached from the
  trunk; the vector critic predicts 8 layer-group distances.

| arm | what it adds or removes |
|---|---|
| B1c | predictor, bucket energy reward |
| B2 | B1c with the setpoint reward |
| B3 | B2 + the energy reading in context + critic |
| B3v | B3 with the vector critic (8 groups) |
| R1 | B3 without the critic |
| R2 | B3 without the energy reading |
| R3 | B3 with the bucket reward |
| R4 | B3 without the predictor |
| R5 | B3 without the setpoint error |
| B4 | B3 with split layers |
| A10 | the predictor alone at the policy's lr (5e-5), 4 h |

## 3.2 Measures

▲ higher is better, ▼ lower is better, ~ a signal that does not rank runs by itself.

- **effective scenes ~** (diversity): replay frames as 16x9 grey, clustered greedily
  (radius 12); exp(entropy of time per scene).
- **skill own ▲** (prediction): 1 - column error / copy error, pooled over one event
  per scene of the run's own play.
- **coverage ▲**: max(skill, 0) x effective scenes.
- **held-out top ▲** (generalization): skill on another run's play, on the 10 % most
  changed patches.
- **energy first -> last ▼**: the trainer's per-turn energy objective, first fifth
  against last fifth of the run (bucket and setpoint have different units).

## 3.3 Raw results

| run | effective scenes ~ | skill own ▲ | coverage ▲ | held-out top ▲ | energy first→last ▼ |
|---|---|---|---|---|---|
| B1c | 25.1 | 0.054 | 1.36 | 0.171 | bucket 0.039→0.029 |
| B2 | 28.1 | −0.128 | 0 | 0.171 | 0.99→0.76 |
| B3 | 24.2 | −0.032 | 0 | 0.172 | 1.27→0.88 |
| B3v | 17.8 | 0.012 | 0.22 | 0.168 | 1.26→0.87 |
| R1 | 11.2 | 0.015 | 0.17 | 0.160 | 1.24→0.91 |
| R2 | 27.2 | −0.018 | 0 | 0.156 | 1.07→0.84 |
| R3 | 31.3 | −0.084 | 0 | 0.196 | bucket 0.083→0.037 |
| R4 | 8.5 | −0.371 | 0 | −0.016 | 1.32→0.89 |
| R5 | 10.1 | −0.222 | 0 | 0.182 | 1.37→1.43 |
| B4 | 14.0 | −0.019 | 0 | 0.158 | 1.26→0.95 |

Also:
- R2 was stopped at 66 min by a false hang kill (since fixed).
- Held-out skill over *all* patches is negative in every run.
- The chunk-2 input's change/power is 0.11-0.16 in every predictor run, against 0.32
  without the predictor.
- A10 (4 h) was still improving at the end: most-changed patches 4.72 against copy
  4.27.
- Self-critic: the model's own expected-score answer correlates ~0 with the return
  (~0.10 on the base model). A fitted value head on the same state correlates
  0.18-0.29.

## 3.4 What we agree these show (user, 2026-12-06)

- **A column predictor of the next input can be learned, and it is a prerequisite.**
  Curiosity and most other intrinsic-RL methods need a prediction of the next input, and the
  transformer does not predict its input this way on its own: without the predictor (R4),
  skill is the worst (−0.37) and held-out skill drops below copy. It also reads the model's
  states without changing the model.
- **Energy setpoint RL is kept over the bucket reward.** Energy-curiosity scored best on the
  earlier metrics, so we keep it. The question is which form of its energy term to use. The bucket reward
  gives no gradient inside its band, so training on it eventually stops. The setpoint distance
  has no such limit. Without the setpoint error (R5), the energy objective got worse over the
  run, the only run where it did.
- **The predictor at the policy's learning rate is kept.** Too slow for a 4-hour test,
  but these models train far longer. 1e-4 stays the default for 2-hour runs.
- **Splitting the layers did not help (B4).** Each layer needs all the signals.
- **The chunk-2 input is still dampened**, so energy is required; how much is open.

## 3.5 Open

- **Does the critic cost diversity, or does pixel diversity miss what the critic
  gains?** It might steer toward abstract rather than pixel differences, or toward
  redundant neurons. A test that separates the two is in TODO_intrinsic_rl.md.
- **Bucket vs V.** The bucket explores more (R3: 31.3 scenes, best held-out top
  0.196), and it is a soft, saturating V whose knobs are the band and the neurons'
  spread (derivation in TODO_intrinsic_rl.md).
- **Change-weighting.** It may explain the negative all-patch held-out skill. Arm U1
  is queued.
- **The energy reading only for the critic.** R2 (no reading) beat B3 on most columns.
- **Action-aware prediction (10b) and the critic fixes.** Next.
