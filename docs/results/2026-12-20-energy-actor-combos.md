# Actor energy combos on Minecraft: floor, frustration, boredom, effect-vs-idle reward (2026-12-20)

One 2 h session per arm on Bee (P40 learner + 2060 actor), one seed each. All arms: learner dose 0.33 with
per-neuron setpoints from file, actor energy as listed. First batch (ENL33 … ENL33FN): code 4469fcc,
graded 2026-12-19. Combos (ENL33TFLN … ENL33FLz): d623c34 (4469fcc + `--wake-no-frustration`), Dec 19
18:30 → Dec 20 09:00 AZ. Grades: Bee `~/results_data/energy_enl_combos/` (health.md, loops.md, wide.jsonl,
trap.txt; script `~/results_data/grade_combo.sh`).

Letters: T = constant actor dose floor 0.002; F = frustration raises the actor dose; L = boredom (the
self-predictor stops learning) raises the actor dose; N = reward for an action's effect compared with doing
nothing (`noop_dev`). The first batch's F, FL and FN also had the floor (they are TF, TFL, TFN); the
combos' Fz, FNz, FLz are the same without it.

| run | actor energy | session |
|---|---|---|
| ENL33 | off | 2 h |
| ENL33T | floor | 2 h |
| ENL33F | floor + frustration | 2 h |
| ENL33FL | floor + frustration + boredom | 2 h |
| ENL33FN | floor + frustration + effect reward | 2 h (rerun) |
| ENL33TFLN | floor + frustration + boredom + effect reward | **64 min** (hang guard: screen frozen 185 s) |
| ENL33N | effect reward only | 2 h |
| ENL33TN | floor + effect reward | 2 h |
| ENL33L | boredom only | **57 min** (hang guard: screen frozen 186 s) |
| ENL33TL | floor + boredom | 2 h |
| ENL33Fz | frustration only | 2 h |
| ENL33FNz | frustration + effect reward | 2 h |
| ENL33FLz | frustration + boredom | 2 h |

## Health card (1st → last third)

| run | pred/copy | effect | pr | actor forced | traps | escaped | median escape s | alarm windows (loops/certain/mash) |
|---|---|---|---|---|---|---|---|---|
| no-training reference | – | .08→.09 | 57.0→57.0 | – | 0 | – | – | 0/6 |
| ENL33 | 3.58→3.70 | .04→.00 | 43.0→30.2 | 0 | 3 | .67 | 8.3 | 9/12 (0/0/9) |
| ENL33T | 3.54→5.97 | .42→– | 42.8→44.8 | .0001 | 22 | .18 | 38.0 | 11/12 (6/5/7) |
| ENL33F (TF) | 5.94→5.39 | –→.00 | 33.5→37.3 | .0032 | 10 | .40 | 27.0 | 12/14 (7/8/9) |
| ENL33FL (TFL) | 9.28→4.94 | .14→– | 34.0→38.3 | .0041 | 21 | .71 | 5.1 | 9/12 (2/0/9) |
| ENL33FN (TFN) | 2.44→4.63 | .32→– | 37.9→41.7 | .0034 | 20 | .75 | 3.7 | 11/12 (0/0/11) |
| ENL33TFLN | 1.74→20.46 | .41→– | 41.6→38.8 | .0029 | 7 | .71 | 19.7 | 5/7 (0/0/5) |
| ENL33N | 3.81→68.76 | .24→– | 34.9→39.5 | 0 | 8 | .25 | 55.9 | 6/12 (0/0/6) |
| ENL33TN | 1.93→3.42 | .61→– | 36.7→36.3 | .0001 | 13 | .39 | 62.4 | 11/12 (0/0/11) |
| ENL33L | 11.49→18.03 | .05→.00 | 38.6→41.1 | .0023 | 1 | 1.0 | 21.4 | 2/6 (2/0/0) |
| ENL33TL | 3.29→8.54 | .03→– | 34.7→41.5 | .0037 | 14 | .29 | 41.9 | 8/12 (4/0/8) |
| ENL33Fz | 4.49→1.90 | .06→.00 | 37.7→43.3 | .0082 | 12 | .25 | 62.1 | 9/12 (0/0/9) |
| ENL33FNz | 2.27→18.11 | .04→.00 | 33.2→37.1 | .0047 | 12 | .42 | 47.3 | 6/12 (5/5/1) |
| ENL33FLz | 7.27→8.15 | .01→– | 39.2→38.3 | .0032 | 17 | .47 | 43.6 | 8/12 (1/0/7) |

Learner forced is .74-.83 → .84-.91 in every run (definition still unchecked: likely the share of changed
entries that were forced).

## Loops (share of wall time in loops > 10 s / > 1 min / > 5 min; longest; stretches > 1 min)

| run | loops | longest (min) | stretches |
|---|---|---|---|
| ENL33 | 0 / 0 / 0 | 0.1 | 0 |
| ENL33T | .32 / .13 / .05 | 6.1 | 8 |
| ENL33F | .12 / .05 / 0 | 2.6 | 9 |
| ENL33FL | .02 / 0 / 0 | 0.3 | 0 |
| ENL33FN | 0 / 0 / 0 | 0.0 | 0 |
| ENL33TFLN | .01 / 0 / 0 | 0.3 | 0 |
| ENL33N | 0 / 0 / 0 | 0.1 | 0 |
| ENL33TN | 0 / 0 / 0 | 0.0 | 0 |
| ENL33L | .03 / 0 / 0 | 0.3 | 0 |
| ENL33TL | .02 / 0 / 0 | 0.3 | 0 |
| ENL33Fz | 0 / 0 / 0 | 0.2 | 0 |
| ENL33FNz | .34 / .15 / 0 | 2.3 | 12 (`0 0 0`, a no-op) |
| ENL33FLz | .03 / 0 / 0 | 0.5 | 0 |

## Behaviour (`wide.py`)

| run | distinct actions | entropy | no-op share | minutes in-world | mined/h | picked/h | m/h | deaths/h | pauses/h | pred/copy ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| ENL33 | .95 | 3.32 | .02 | 14 | 81 | 0 | 913 | 4.2 | 15.5 | 3.65 |
| ENL33T | .59 | 2.80 | 0 | 105 | 11 | 1.7 | 262 | 0.6 | 9.0 | 2.31 |
| ENL33F | .29 | 3.37 | 0 | 120 | 0.5 | 0.5 | 163 | 3.0 | 0.2 | 5.00 |
| ENL33FL | .74 | 4.28 | 0 | 70 | 15 | 2.6 | 405 | 6.0 | 55.5 | 4.45 |
| ENL33FN | .97 | 4.85 | 0 | 78 | 43 | 7.7 | 318 | 1.5 | 76.0 | 2.98 |
| ENL33TFLN | 1.0 | 3.72 | .001 | 47 | 10 | 24.1 | 431 | 5.1 | 23.0 | 5.26 |
| ENL33N | .96 | 4.23 | 0 | 93 | 12 | 1.9 | 264 | 1.9 | 3.5 | 20.98 |
| ENL33TN | 1.0 | 3.80 | .001 | 115 | 15 | 3.1 | 851 | 1.6 | 4.5 | 2.28 |
| ENL33L | .32 | 4.07 | .074 | 7 | 27 | 0 | 1257 | 8.9 | 0 | 18.54 |
| ENL33TL | .75 | 4.67 | .003 | 82 | 12 | 0.7 | 262 | 5.1 | 8.0 | 6.17 |
| ENL33Fz | .92 | 3.73 | .001 | 115 | 6 | 1.0 | 158 | 1.6 | 14.5 | 2.77 |
| ENL33FNz | .53 | 4.36 | .182 | 85 | 13 | 2.1 | 160 | 1.4 | 4.5 | 12.93 |
| ENL33FLz | 1.0 | 4.24 | 0 | 56 | 8 | 0 | 558 | 7.5 | 21.5 | 5.22 |

(`wide.py`'s per-action effect and action mix read the first batch's effect file only; for the combos use
the health card's effect column.)

## Traps (`trap_report.py`)

| run | traps | escaped | timeouts | escaped 1st / 2nd half | median trap s 1st / 2nd half | frustration in / out of traps | twitches in traps |
|---|---|---|---|---|---|---|---|
| ENL33 | 3 | 2 | 1 | 1/1, 1/2 | 2.6 / 67.0 | .007 / .081 | 0 |
| ENL33T | 22 | 4 | 18 | 4/11, 0/11 | 120 / 120 | .13 / .08 | 40 |
| ENL33F | 10 | 4 | 6 | 3/5, 1/5 | 81 / 120 | .31 / .07 | 19 |
| ENL33FL | 21 | 15 | 6 | 8/10, 7/11 | 4.1 / 53 | .09 / .10 | 127 |
| ENL33FN | 20 | 15 | 5 | 5/10, 10/10 | 61 / 9.2 | .13 / .06 | 9 |
| ENL33TFLN | 7 | 5 | 2 | 2/3, 3/4 | 82 / 26 | .13 / .08 | 28 |
| ENL33N | 8 | 2 | 6 | 2/4, 0/4 | 114 / 120 | .06 / .06 | 5 |
| ENL33TN | 13 | 5 | 8 | 2/6, 3/7 | 120 / 120 | .15 / .08 | 18 |
| ENL33L | 1 | 1 | 0 | 0/0, 1/1 | – / 21 | .24 / .08 | 0 |
| ENL33TL | 14 | 4 | 10 | 3/7, 1/7 | 120 / 120 | .05 / .07 | 125 |
| ENL33Fz | 12 | 3 | 9 | 2/6, 1/6 | 120 / 120 | .07 / .03 | 4 |
| ENL33FNz | 12 | 5 | 7 | 2/6, 3/6 | 120 / 92 | .06 / .08 | 9 |
| ENL33FLz | 17 | 8 | 9 | 4/8, 4/9 | 101 / 120 | .14 / .12 | 94 |

## Observations (no verdict)

- Highest escape shares among full 2 h runs: floor + frustration + effect reward (.75, 10/10 in the second
  half) and floor + frustration + boredom (.71). Without the floor, the same combos escape .42 (FNz) and .47
  (FLz). Frustration alone without the floor (Fz) escapes .25.
- Effect reward alone (N) and floor + effect reward (TN) escape .25 / .39; their second halves do not improve.
- Floor + frustration + boredom + effect reward (TFLN) escaped 5 of 7 in its 64 min, with the
  self-predictor's error ratio rising to 20x copy by the last third.
- Prediction vs copy blows up in several combos (N 68.8, TFLN 20.5, L 18.0, FNz 18.1 in the last third);
  it improves in Fz (4.49 → 1.90) and stays low in TN (1.9 → 3.4).
- Loops: only the floor alone (T), floor + frustration (F) and frustration + effect reward without the floor
  (FNz, looping a no-op `0 0 0`, 18% no-op share) spend more than 10% of the time in loops > 10 s.
- One seed per arm and in-world minutes range 7-120, so differences of a few traps are within noise.
