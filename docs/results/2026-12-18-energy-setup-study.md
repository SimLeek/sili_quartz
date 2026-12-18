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
