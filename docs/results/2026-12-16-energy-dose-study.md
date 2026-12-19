# Energy dose study: the dose is a timescale, the site setpoint is the problem (2026-12-16)

Why: the chat-trap arms with actor energy at dose 33 (TRAP_B, TRAP_C) mashed keys and the mouse.
Dose 33 came from the text runs, not from play. Before choosing a dose, this study asks what the
dose does and how much forced activity each choice would cause.

**Caveat on the motivating runs.** Every B and C run that mashed was also a stale-adapter run: its
actor played without learned weights for 79–100% of the session. A previous run under the same name
left its LoRA packet in /dev/shm, fixed in d267569 and train_session3.sh. The one valid dose-33 run
(TRAP_C, seed 1) did not mash: median mouse move 5–10. The analysis below does not depend on those
runs.

## What the dose does

Per neuron, energy is a leaky integrator:
`e ← (1 − decay)·e + drive + noise − cost·|x|`.
It is forced to fire at e ≥ 2 and shut off at e ≤ −2. The dose multiplies drive, cost, decay and
noise together, so each neuron's settling point `decay_div·(1 − r/drive_mult)` does not depend on the
dose. The dose sets the integration time, 1/decay tokens. A decision is about 270 tokens (222 frame,
27 action, prompt), roughly 600 tokens/s of play.

| dose | integration time (tokens) | play time | stationary noise sd (fire threshold 1 away) |
|---|---|---|---|
| 0.1 | 170k–530k | 5–15 min | 0.001–0.002 |
| 1 | 17k–53k | 30–90 s | 0.002–0.006 |
| 10 | 1.7k–5.3k | 3–9 s | 0.005–0.020 |
| 33 | 520–1.6k | 1–3 s | 0.010–0.037 |

The noise term is negligible at every dose. What forces a neuron is its own activity: its average
sitting outside the band, or a deviation lasting longer than the integration time.

## Predicted forced share (tools/probes/energy_force_predict.py)

The predictor replays 400 consecutive decisions of TRAP_A_n3 (play plus a menu stretch) with energy
off, then runs each site's integrator on that activity at each dose. It is linear (no reset after a
forced event), so the numbers are an upper bound. Data:
`~/results_data/energy_target/force_trap_a_n3.jsonl`. Values are % forced up / % forced down.

| start | frames | site | 0.1 | 1 | 3 | 10 | 33 |
|---|---|---|---|---|---|---|---|
| long-running actor, site setpoint | play | MLP | 14.7/2.9 | 14.9/2.9 | 15.1/2.9 | 15.3/2.9 | 15.4/3.0 |
| | play | embed | 52.1/4.8 | 52.1/4.8 | 52.0/4.8 | 51.9/4.8 | 51.9/4.8 |
| | play | merger | 13.4/6.2 | 13.3/6.3 | 14.4/6.2 | 15.7/6.2 | 16.2/6.2 |
| per-neuron setpoints (trained limit) | play | MLP | 0/0 | 0.05/0 | 0.14/0 | 0.21/0.01 | 0.25/0.01 |
| | play | merger | 0/0 | 0.02/0.02 | 0.18/0.03 | 0.62/0.03 | 0.78/0.05 |
| | menu (static) | merger | 0/0 | 0/0 | 0.16/0 | 2.8/0 | 9.4/0.1 |
| | menu (static) | attn | 0/0 | 0/0 | 0.02/0 | 0.39/0 | 2.2/0.06 |
| from rest (learner windows) | play | MLP | 0/0.5 | 7.7/2.1 | 13.2/2.7 | 15.1/2.9 | 15.4/3.0 |

- **The site setpoint is the problem, not the dose.** A long-running actor settles with 15% of MLP,
  18% of attention and 52% of input-embedding neurons forced to fire, at every dose. The dose only
  sets how fast it gets there.
- **Per-neuron setpoints remove the forcing in play.** Each neuron is held to its own long-run rate
  (ScanSite.rate). The predictor's trained-limit start removes each neuron's offset, which is what
  per-neuron setpoints do. Forcing in play stays under 0.3% at every dose, while static screens are
  still forced at dose ≥ 3.

## Learner energy and the tether target (tools/probes/energy_target_probe.py)

16 gameplay windows were replayed with the learner's calibrated energy, starting from rest. The
table gives the relative change of the next frame's embeddings (the tether target) against an
energy-off pass, and the share of merger entries changed.

| dose | 0.1 | 0.33 | 1 | 3 | 10 | 33 |
|---|---|---|---|---|---|---|
| target change | 0 | 0 | 46% | 53% | 54% | 58% |
| merger entries changed | 0.04% | 0.04% | 0.11% | 0.13% | 0.22% | 1.25% |

A forced fire outputs 2 in the site's units, about 10× the site's mean activity. So 0.1% of entries
moves the target by about half. Kept as is (user): energy stays on during predictor work, since it is
meant to bring the network to a healthy state. Energy curiosity (Tin3_et_curio, 11-27) won with
input-side energy at dose 33. Per-neuron setpoints change what its reward (setpoint distance) reads,
so the reward may need revisiting.

## The base model's neurons (energy_calibrate.py --rates-out, ref t_CMB)

Per site, 40 gameplay windows. Data: `~/runs/energy_calibration_rates.json` and `energy_rates_base.pt`.

- **Rates across neurons are narrow, not brain-like.** The sd of log rate is 0.2–0.48, spanning
  0.4–1.4 decades between the 1st and 99th percentile. The brain's rates are lognormal over about 3
  decades ([Buzsáki & Mizuseki 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4051294)). The upper
  tail is heavier than lognormal: log skew +0.2 to +3.6, heaviest in the last layer (mlp23: Hill
  index 1.1 over the top 5%).
- **The model is dense.** The median neuron is above 0.1× its site mean on 94–98% of tokens. A
  duty-cycle cap against always-on neurons caught 100% of neurons and was removed (d267569).
- **Activation periods are heavy-tailed.** Runs of consecutive active tokens have a median of 7–15
  tokens and a 99.9th percentile of 140–2,134. Hill index 1.7–2.8, and 1.1–1.5 in the last layer:
  power-law-like, as avalanche durations are ([Beggs & Plenz 2003](https://pmc.ncbi.nlm.nih.gov/articles/PMC6741045)).
- **Activity over time is steadier than exponential.** The coefficient of variation is 0.4–0.8,
  against 1 for the exponential reported in cortex
  ([Baddeley et al. 1997](https://pmc.ncbi.nlm.nih.gov/articles/PMC1688734)).

## Open questions (user, 2026-12-16)

- **The floor and ceiling are arbitrary.** Per site, they sit at the 0.1% and 99.9% quantiles of
  the base model's rates. That clips no healthy neuron but allows any site to drift within its
  range. Real networks keep site-level statistics too. Without them a small section could come to
  do most of the work (far heavier-tailed than lognormal), or work could spread far more evenly,
  depending on the task.
- **Why the rates are narrower than the brain's lognormal is unknown.** It could come from density,
  from hardware, or from an information-theoretic problem that needs fixing.
- **Whether per-neuron setpoints help at all is open.** It remains to be seen whether they improve
  curiosity or other training, or mainly counter dead neurons at much larger scales. The aim is
  near-zero forced firing in regular play, with every neuron still eventually firing (the floor
  guarantees it).
- **When energy should run is open:** during sleep only, or always.
