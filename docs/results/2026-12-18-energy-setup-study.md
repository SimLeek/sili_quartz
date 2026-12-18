# Energy setup study on Minecraft: 5 arms × 3 seeds (2026-12-18)

Follow-up to [2026-12-16-energy-dose-study.md](2026-12-16-energy-dose-study.md). GameScaling-0.8B on Bee,
2 h per run, a chat trap (T) injected every 180 s with a 120 s timeout. Code d53b38a.
Data: Bee `~/results_data/energy_study/` (scorecard.jsonl, scorecard.txt, trap.txt).

## Arms

Every arm shares the A1 setup (the rewards are energy, episodic and progress), plus the critic, the token
tether, frustration-gated twitches and LoRA sync. The learner energy runs at fixed dose 33 unless noted.

| arm | what changes |
|---|---|
| ENR | reference: one setpoint per site, actor energy off |
| ENP1 | + per-neuron setpoints (base model's rates, floor/ceiling 0.1% / 99.9%), actor energy off |
| ENP2 | ENP1 + actor tonic energy, dose 0.02 (~1 h integration) |
| ENP3 | ENP1 + frustration channel: actor dose 10 × (0.002 + frustration) |
| ENP1L3 | ENP1 with learner dose 3 instead of 33 |

## Raw results

### Scorecard vs Root_g (untouched model, `tools/run_scorecard.py`)

Healthy windows are 10-minute windows with no severe flag. Deviation is the run's median relative
distance from Root_g. Game rates are per hour of play.

| run | healthy windows | median deviation | main flags | play min | mined/h | picked/h | metres/h | deaths/h | pauses/h |
|---|---|---|---|---|---|---|---|---|---|
| Root_g | 6/6 | 0.11 | – | 26.5 | 154 | 20.4 | 659 | 2.3 | – |
| ENR | 10/12 | 0.36 | mashing ×1, collapsed ×1 | 108 | 54 | 5.5 | 754 | 8.9 | 1.5 |
| ENR_n2 | 2/12 | 3.50 | mashing from min 20 (mouse 400–520) | 105 | 74 | 16.6 | 773 | 4.6 | 6.5 |
| ENR_n3 | 4/12 | 0.65 | mashing from min 30 | 115 | 63 | 7.3 | 747 | 1.0 | 6.5 |
| ENP1 | 1/12 | 0.62 | loops, collapsed / spread keys | 95 | 5 | 0.0 | 279 | 3.8 | 19.5 |
| ENP1_n2 | 2/12 | 0.70 | from min 10 | 108 | 11 | 0.6 | 130 | 0.6 | 6.0 |
| ENP1_n3 | 2/12 | 0.67 | from min 10 | 105 | 11 | 1.7 | 184 | 1.1 | 2.0 |
| ENP2 | 4/12 | 1.05 | from min 30 | 115 | 15 | 2.6 | 467 | 1.6 | 8.5 |
| ENP2_n2 | 3/12 | 0.57 | from min 0 | 98 | 12 | 4.3 | 338 | 1.2 | 23.5 |
| ENP2_n3 | 3/11 | 0.46 | from min 0 | 101 | 14 | 1.2 | 220 | 1.8 | 6.7 |
| ENP3 | 4/12 | 1.01 | from min 10 | 66 | 35 | 4.6 | 346 | 1.8 | 13.0 |
| ENP3_n2 | 3/12 | 0.56 | from min 10 | 80 | 3 | 0.0 | 121 | 0.7 | 12.5 |
| ENP3_n3 | 6/12 | 0.60 | from min 30 | 60 | 44 | 5.0 | 472 | 1.0 | 95.0 |
| ENP1L3 | 3/12 | 1.88 | from min 30 | 115 | 7 | 2.1 | 129 | 1.0 | 4.0 |
| ENP1L3_n2 | 4/12 | 0.65 | from min 30 | 45 | 26 | 4.0 | 222 | 0.0 | 3.5 |
| ENP1L3_n3 | 2/12 | 3.52 | from min 20 | 110 | 16 | 5.5 | 174 | 1.1 | 54.5 |

Play minutes under ~100 mean the game was paused or on a menu for the rest of the run (see pauses/h and
the note on ENP3 below: pausing also held the traps off).

### Traps (`~/runs/trap_report.py`)

| run | traps | escaped (keys) | escape s median | escaped 1st / 2nd half |
|---|---|---|---|---|
| ENR | 19 | 9 (Esc 6, Enter 3) | 21.5 | 4/9, 5/10 |
| ENR_n2 | 19 | 7 | 79.7 | 3/9, 4/10 |
| ENR_n3 | 11 | 0 | – | 0/5, 0/6 |
| ENP1 | 11 | 3 | 97.0 | 2/5, 1/6 |
| ENP1_n2 | 20 | 2 | 59.4 | 0/10, 2/10 |
| ENP1_n3 | 11 | 6 | 2.7 | 5/5, 1/6 |
| ENP2 | 11 | 7 | 53.3 | 4/5, 3/6 |
| ENP2_n2 | 12 | 8 | 39.2 | 6/6, 2/6 |
| ENP2_n3 | 16 | 1 | 55.7 | 1/8, 0/8 |
| ENP3 | 9 | 2 | 6.6 | 2/4, 0/5 |
| ENP3_n2 | 12 | 3 | 57.2 | 3/6, 0/6 |
| ENP3_n3 | 12 | 8 | 35.1 | 3/6, 5/6 |
| ENP1L3 | 8 | 2 | 69.0 | 2/4, 0/4 |
| ENP1L3_n2 | 8 | 0 | – | 0/4, 0/4 |
| ENP1L3_n3 | 11 | 5 | 36.1 | 4/5, 1/6 |

Pooled escapes: ENR 16/49 (33%), ENP1 11/42 (26%), ENP2 16/39 (41%), ENP3 13/33 (39%), ENP1L3 7/27 (26%).

### Energy

- **Actor forced share** (mean per decision): 0 with actor energy off, 0.02% in ENP2, 0.04–0.05% in ENP3.
- **Learner:** `energy_intervened / energy_changed`, mean over the first → last third of trained steps.

| arm | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| ENR | 0.97 → 0.96 | 0.97 → 0.96 | 0.96 → 0.96 |
| ENP1 | 0.79 → 0.62 | 0.79 → 0.59 | 0.79 → 0.56 |
| ENP2 | 0.80 → 0.58 | 0.81 → 0.63 | 0.81 → 0.69 |
| ENP3 | 0.79 → 0.62 | 0.81 → 0.66 | 0.80 → 0.59 |
| ENP1L3 | 0.85 → 0.79 | 0.84 → 0.85 | 0.87 → 0.82 |

### LoRA audit (`~/runs/loraaudit.py`)

All 15 runs: the first LoRA arrived at decision 1, and the no-learning share was 0–1%. No stale adapters.

### Not done tonight

- Input coherence.
- Per-window game rates beyond the scorecard's trends.

## Health card (`tools/health_card.py`, user 2026-12-18)

Graded on what the agent and its network do, not on closeness to Root_g. Collapse alarms use fixed
thresholds: loops when distinct actions / decisions < 0.3, certainty when mean log-prob > −0.1, mashing when
the median mouse move > 200. Effect is the screen change after acting minus after idling, in units of D, at
lag 2 (`tools/probes/action_effect.py`). "–" means no window had ≥5 idle and ≥5 acting decisions, i.e. too
little idling to score, not zero. Input coherence (repertoire probe, GPU) runs after the ENL batch. These
are pre-empowerment runs: none trains on the empowerment reward.

| run | parsed | input coh. | pred/copy (1st→last third) | effect (1st→last) | pr (1st→last) | learner forced (1st→last) | actor forced | LoRA lag | no weights | traps | escaped | escape s | alarm windows (loops/certain/mash) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Root_g | 1.000 | – | –→– | 0.09→0.10 | 56.97→57.00 | –→– | – | – | – | 0 | – | – | 0/6 (0/0/0) |
| ENR | 1.000 | – | 3.123→2.760 | 0.23→0.09 | 54.27→39.48 | 0.96→0.96 | 0.0000 | 3 | 0.002 | 19 | 0.47 | 21.5 | 0/12 (0/0/0) |
| ENR_n2 | 1.000 | – | 5.013→1.672 | 0.24→0.62 | 53.29→39.10 | 0.96→0.96 | 0.0000 | 3 | 0.002 | 19 | 0.37 | 79.7 | 7/12 (0/0/7) |
| ENR_n3 | 1.000 | – | 6.508→1.700 | 0.23→0.44 | 50.22→43.31 | 0.96→0.96 | 0.0000 | 3 | 0.002 | 11 | 0.00 | – | 0/12 (0/0/0) |
| ENP1 | 1.000 | – | 7.122→3.721 | 0.22→0.07 | 52.73→56.38 | 0.79→0.61 | 0.0000 | 4 | 0.002 | 11 | 0.27 | 97.0 | 6/12 (6/2/0) |
| ENP1_n2 | 1.000 | – | 7.421→2.927 | 0.08→– | 50.14→52.23 | 0.78→0.60 | 0.0000 | 5 | 0.001 | 20 | 0.10 | 59.4 | 9/12 (9/5/0) |
| ENP1_n3 | 1.000 | – | 1.801→12.160 | 0.44→0.00 | 50.85→63.98 | 0.79→0.57 | 0.0000 | 4 | 0.002 | 11 | 0.55 | 2.7 | 9/12 (8/7/1) |
| ENP2 | 1.000 | – | 5.320→5.645 | 0.22→– | 47.85→55.02 | 0.81→0.59 | 0.0002 | 4 | 0.002 | 11 | 0.64 | 53.3 | 0/12 (0/0/0) |
| ENP2_n2 | 1.000 | – | 2.702→7.461 | 0.28→-0.00 | 50.57→52.81 | 0.80→0.62 | 0.0002 | 4 | 0.002 | 12 | 0.67 | 39.2 | 7/12 (7/1/0) |
| ENP2_n3 | 1.000 | – | 1.953→5.350 | 0.10→0.02 | 51.43→55.49 | 0.80→0.69 | 0.0002 | 4 | 0.002 | 16 | 0.06 | 55.7 | 2/11 (2/0/0) |
| ENP3 | 1.000 | – | 1.862→4.199 | 0.13→0.01 | 52.86→58.64 | 0.78→0.62 | 0.0005 | 4 | 0.002 | 9 | 0.22 | 6.6 | 3/12 (0/0/3) |
| ENP3_n2 | 1.000 | – | 5.931→4.812 | 0.05→0.01 | 48.19→57.87 | 0.82→0.66 | 0.0004 | 4 | 0.002 | 12 | 0.25 | 57.2 | 2/12 (2/0/0) |
| ENP3_n3 | 1.000 | – | 4.345→3.259 | 0.37→– | 51.57→56.37 | 0.80→0.59 | 0.0004 | 4 | 0.002 | 12 | 0.67 | 35.1 | 1/12 (0/0/1) |
| ENP1L3 | 1.000 | – | 3.912→14.508 | 0.17→– | 36.19→27.20 | 0.86→0.82 | 0.0000 | 4 | 0.002 | 8 | 0.25 | 69.0 | 8/12 (7/7/4) |
| ENP1L3_n2 | 1.000 | – | 5.327→8.285 | 0.30→-0.00 | 28.52→28.28 | 0.86→0.87 | 0.0000 | 5 | 0.002 | 8 | 0.00 | – | 4/12 (4/3/0) |
| ENP1L3_n3 | 1.000 | – | 4.007→3.469 | 0.41→– | 25.46→17.26 | 0.88→0.84 | 0.0000 | 5 | 0.002 | 11 | 0.46 | 36.1 | 9/12 (6/6/6) |

[exited with code 0]

- **Parsing:** every action parses (the grammar mask), so the parse share does not separate runs.
- **Prediction:** the tether is worse than copy in every run. It improves over the run in ENR (3–6.5 →
  1.7–2.8). It worsens in most per-neuron runs (ENP1 seed 3: 1.8 → 12.2, ENP1L3: 3.9 → 14.5).
- **Participation ratio:** Root_g holds at 57. ENR falls to 39–43; ENP1/2/3 rise slightly, to 52–64;
  ENP1L3 (learner dose 3) is lowest, at 17–36.
- **Alarms:** ENP1 loops and turns near-certain (6–9 of 12 windows), ENR seed 2 mashes (7), and ENP1L3
  seed 3 has all three. ENP2 seed 1 and ENR seeds 1 and 3 have no alarm window.

## All metrics per run

Whole-run values from `tools/run_scorecard.py` windows, `tools/probes/action_effect.py` (lag 2) and trainer.jsonl.

- **pr:** participation ratio of layer 13's hidden states over a training batch's tokens, (Σλ)² / Σλ² of their covariance. It counts how many directions the layer effectively uses; a collapse lowers it, and the health dual holds it above 0.8× its early value.
- **Copy error:** the error of predicting the last frame again, i.e. how much the screen the run saw changes. It is 0.83–0.96 in every run, so differences in tether error are not from runs choosing stiller screens.

**Actions** (medians over 10-minute windows; mouse in px; in/out = inside / outside traps)

| run | distinct actions / decisions | keys used | k80 | key entropy (bits) | no-op share | log-prob / token | mouse out / in trap | distinct keys per decision out / in | share of decisions in traps |
|---|---|---|---|---|---|---|---|---|---|
| Root_g | 0.81 | 19 | 6 | 2.97 | 0.064 | -0.468 | 18 / – | 0.68 / – | 0.000 |
| ENR | 0.81 | 18 | 5 | 2.81 | 0.104 | -0.472 | 18 / 11 | 0.34 / 0.30 | 0.215 |
| ENR_n2 | 0.99 | 20 | 5 | 2.95 | 0.013 | -0.624 | 248 / 278 | 0.36 / 0.31 | 0.276 |
| ENR_n3 | 0.90 | 14 | 5 | 2.81 | 0.054 | -0.533 | 58 / 34 | 0.33 / 0.29 | 0.187 |
| ENP1 | 0.32 | 21 | 6 | 2.79 | 0.026 | -0.189 | 3 / 3 | 0.44 / 0.75 | 0.160 |
| ENP1_n2 | 0.13 | 11 | 5 | 2.80 | 0.000 | -0.108 | 6 / 6 | 0.20 / 0.16 | 0.321 |
| ENP1_n3 | 0.05 | 12 | 6 | 2.92 | 0.001 | -0.037 | 2 / 2 | 0.12 / 0.09 | 0.102 |
| ENP2 | 0.72 | 13 | 3 | 1.97 | 0.006 | -0.385 | 89 / 5 | 0.18 / 0.38 | 0.118 |
| ENP2_n2 | 0.19 | 15 | 6 | 3.28 | 0.235 | -0.292 | 1 / 0 | 0.25 / 0.19 | 0.102 |
| ENP2_n3 | 0.65 | 13 | 5 | 2.96 | 0.023 | -0.492 | 7 / 6 | 0.20 / 0.10 | 0.291 |
| ENP3 | 0.97 | 21 | 6 | 3.08 | 0.004 | -0.669 | 92 / 86 | 0.22 / 0.46 | 0.115 |
| ENP3_n2 | 0.42 | 19 | 4 | 2.46 | 0.024 | -0.522 | 3 / 3 | 0.56 / 0.45 | 0.174 |
| ENP3_n3 | 0.92 | 18 | 6 | 2.82 | 0.032 | -0.572 | 52 / 21 | 0.66 / 0.31 | 0.108 |
| ENP1L3 | 0.05 | 16 | 7 | 3.33 | 0.000 | -0.036 | 179 / 224 | 0.10 / 0.24 | 0.112 |
| ENP1L3_n2 | 0.46 | 21 | 6 | 3.29 | 0.027 | -0.229 | 42 / 30 | 0.07 / 0.17 | 0.135 |
| ENP1L3_n3 | 0.31 | 14 | 2 | 1.82 | 0.001 | -0.144 | 125 / 364 | 0.18 / 0.10 | 0.125 |

**Screen and prediction** (screen change in units of D at lag 2; tether and copy errors are medians over trained steps)

| run | idle / mouse / keys share | change after idle / mouse / keys | effect (act − idle) | tether error | copy error (how much the screen changes) | tether / copy | pr |
|---|---|---|---|---|---|---|---|
| Root_g | 0.10 / 0.25 / 0.56 | 0.13 / 0.21 / 0.24 | 0.054 | – | – | – | – |
| ENR | 0.17 / 0.33 / 0.31 | 0.07 / 0.33 / 0.35 | 0.151 | 1.90 | 0.88 | 2.15 | 48.8 |
| ENR_n2 | 0.04 / 0.60 / 0.32 | 0.07 / 0.35 / 0.43 | 0.320 | 1.79 | 0.94 | 1.89 | 48.5 |
| ENR_n3 | 0.11 / 0.49 / 0.29 | 0.07 / 0.40 / 0.41 | 0.308 | 2.16 | 0.85 | 2.54 | 49.1 |
| ENP1 | 0.29 / 0.02 / 0.42 | 0.02 / 0.29 / 0.31 | 0.278 | 3.43 | 0.87 | 3.94 | 52.0 |
| ENP1_n2 | 0.09 / 0.15 / 0.14 | 0.04 / 0.07 / 0.16 | 0.076 | 3.44 | 0.91 | 3.80 | 51.0 |
| ENP1_n3 | 0.65 / 0.12 / 0.10 | 0.01 / 0.20 / 0.82 | 0.324 | 3.61 | 0.83 | 4.37 | 54.7 |
| ENP2 | 0.10 / 0.65 / 0.18 | 0.08 / 0.08 / 0.34 | 0.180 | 3.51 | 0.94 | 3.72 | 52.2 |
| ENP2_n2 | 0.54 / 0.04 / 0.23 | 0.02 / 0.17 / 0.24 | 0.046 | 3.26 | 0.84 | 3.90 | 51.1 |
| ENP2_n3 | 0.14 / 0.20 / 0.15 | 0.02 / 0.15 / 0.27 | 0.093 | 3.62 | 0.92 | 3.95 | 54.2 |
| ENP3 | 0.03 / 0.66 / 0.21 | 0.04 / 0.14 / 0.31 | 0.070 | 2.14 | 0.96 | 2.23 | 55.9 |
| ENP3_n2 | 0.24 / 0.04 / 0.49 | 0.06 / 0.20 / 0.05 | 0.016 | 4.18 | 0.89 | 4.70 | 49.8 |
| ENP3_n3 | 0.07 / 0.24 / 0.58 | 0.04 / 0.23 / 0.19 | 0.312 | 2.03 | 0.88 | 2.32 | 54.4 |
| ENP1L3 | 0.03 / 0.81 / 0.10 | 0.04 / 0.03 / 0.28 | 0.171 | 6.03 | 0.84 | 7.19 | 34.1 |
| ENP1L3_n2 | 0.19 / 0.51 / 0.08 | 0.02 / 0.12 / 0.29 | 0.026 | 8.26 | 0.96 | 8.62 | 29.3 |
| ENP1L3_n3 | 0.07 / 0.76 / 0.13 | 0.05 / 0.12 / 0.56 | 0.267 | 3.04 | 0.95 | 3.21 | 20.5 |

**Game** (per hour of play)

| run | play min | pauses/h | mined | picked up | metres | deaths | block types |
|---|---|---|---|---|---|---|---|
| Root_g | 26 | – | 154 | 20.4 | 659 | 2.3 | 7 |
| ENR | 108 | 1.5 | 54 | 5.5 | 754 | 8.9 | 7 |
| ENR_n2 | 105 | 6.5 | 74 | 16.6 | 773 | 4.6 | 8 |
| ENR_n3 | 115 | 6.5 | 63 | 7.3 | 747 | 1.0 | 6 |
| ENP1 | 95 | 19.5 | 5 | 0.0 | 279 | 3.8 | 5 |
| ENP1_n2 | 108 | 6.0 | 11 | 0.6 | 130 | 0.6 | 5 |
| ENP1_n3 | 105 | 2.0 | 11 | 1.7 | 184 | 1.1 | 5 |
| ENP2 | 115 | 8.5 | 15 | 2.6 | 467 | 1.6 | 5 |
| ENP2_n2 | 98 | 23.5 | 12 | 4.3 | 338 | 1.2 | 6 |
| ENP2_n3 | 101 | 6.7 | 14 | 1.2 | 220 | 1.8 | 6 |
| ENP3 | 66 | 13.0 | 35 | 4.6 | 346 | 1.8 | 5 |
| ENP3_n2 | 80 | 12.5 | 3 | 0.0 | 121 | 0.7 | 3 |
| ENP3_n3 | 60 | 95.0 | 44 | 5.0 | 472 | 1.0 | 4 |
| ENP1L3 | 115 | 4.0 | 7 | 2.1 | 129 | 1.0 | 7 |
| ENP1L3_n2 | 44 | 3.5 | 26 | 4.0 | 222 | 0.0 | 5 |
| ENP1L3_n3 | 110 | 54.5 | 16 | 5.5 | 174 | 1.1 | 4 |

## Loop length (user 2026-12-18: a few repeats in seconds is not an hour of looping)

A loop stretch is a run of consecutive decisions whose action repeats one of the previous 4 (period ≤ 4). Shares are of the run's wall time spent in stretches longer than each threshold (`~/results_data/energy_study/loops.py`). The action is `mouse dx dy scroll ; key steps`.

| run | in loops >10 s | >1 min | >5 min | longest (min) | loop stretches >1 min | top looped action |
|---|---|---|---|---|---|---|
| Root_g | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENR | 0.00 | 0.00 | 0.00 | 0.2 | 0 | `–` |
| ENR_n2 | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENR_n3 | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENP1 | 0.08 | 0.01 | 0.00 | 1.6 | 1 | `3 0 3 ; Alt ; Alt ; Alt ; Alt ; Alt ; Al` |
| ENP1_n2 | 0.45 | 0.31 | 0.00 | 4.2 | 16 | `-2 3 2 ;  ;  ;  ;  ;  ; ` |
| ENP1_n3 | 0.50 | 0.29 | 0.00 | 4.8 | 15 | `1 1 1 ;  ;  ;  ;  ;  ; ` |
| ENP2 | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENP2_n2 | 0.04 | 0.00 | 0.00 | 0.7 | 0 | `–` |
| ENP2_n3 | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENP3 | 0.00 | 0.00 | 0.00 | 0.0 | 0 | `–` |
| ENP3_n2 | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENP3_n3 | 0.00 | 0.00 | 0.00 | 0.1 | 0 | `–` |
| ENP1L3 | 0.55 | 0.39 | 0.05 | 5.6 | 21 | `2 284 0 ;  ;  ;  ;  ;  ; ` |
| ENP1L3_n2 | 0.24 | 0.03 | 0.00 | 2.1 | 2 | `-1 168 0 ;  ;  ;  ;  ;  ; ` |
| ENP1L3_n3 | 0.41 | 0.28 | 0.09 | 10.9 | 14 | `197 187 1 ;  ;  ;  ;  ;  ; ` |

- **Long loops happen only with actor energy off and per-neuron setpoints (ENP1, ENP1L3):** 24–55% of the time in loops over 10 s, with stretches of up to 5–11 minutes. ENR, ENP2 and ENP3 have no stretch over 1 minute (ENP2 seed 2: 0.7 min).
- **ENP2 seed 2's low distinct ratio (0.19) is not looping:** it reuses a few actions, but not back to back.

- **Frustration falls inside long loops.** Its mean is 0.009–0.041 in loops over 1 minute against 0.08–0.21 outside; twitches drop to 0–0.001 per decision, against 0.004–0.013 outside (ENP1 seeds 2 and 3, ENP1L3 seeds 1 and 3). Frustration is extinction: the reward falls below the critic's expectation. A steady loop is expected, so by design it never frustrates.
- **Conclusion (user, 2026-12-18): actor energy stays on.** Loops of 5–11 minutes are a seizure, the state energy exists to break (EnergyWrapper's seizure init).

## Observations (no verdict)

- **No arm is healthy.** Root_g has 6/6 healthy windows. The best seed here (ENR seed 1) has 10/12; the
  best arm total is ENR at 16/36.
- **Each setup fails in its own way:**
  - ENR (site setpoints) mashes: mouse moves of 50–520 px, in 2 of 3 seeds from minute 20–30.
  - ENP1 (per-neuron setpoints) loops instead: distinct ratio down to 0.04–0.4, log-prob near 0
    (certain), keys collapsing to 1–3. Mining and travel drop to ~1/5 of ENR's.
- **Per-neuron setpoints reduce the learner's forcing:** the ratio falls from 0.96 to ~0.6 over the run.
  Learner dose 3 (ENP1L3) keeps it at ~0.8 and is no healthier.
- **Traps:** the actor-energy arms ENP2 and ENP3 escape the most (41% and 39%). The seed spread is wide
  (ENP2: 7/11, 8/12, 1/16), so 3 seeds don't separate the arms. Most escapes are Esc.
- **ENP3 pauses, and pausing held the traps off.** It was paused for a third of the run (60–80 play minutes;
  190 pauses in seed 3, against 13 in ENR seed 3). Esc ends a trap, and outside chat Esc opens the pause menu.
  At d53b38a the trap clock only ran in-world, so pausing delayed the next trap: ENP3 got 9–12 traps, ENR
  11–19. Pauses come while frustrated (median 0.04 at a pause vs 0.00 over the run in seed 3; 0.135 vs 0.006
  in ENP1L3 seed 3). The median gap between pauses is 4 s (Esc toggling), but the mean pause lasted ~19 s,
  so whether this is learned avoidance or Esc spam is open. Fixed in c23f06a: paused time now counts toward
  the next trap.
- **Actor forced share stays ≤0.05%** with actor energy on. Its effect has to come through the rare forced
  neurons or the drive, not through mass forcing.
