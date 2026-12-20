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

## Effect reward fixes (EFX, 2026-12-20)

Same setup as ENL33FN (floor + frustration + effect reward, 2 h, one seed each). The effect reward
`noop_dev` divides each cell's squared change by the slot predictor's running residual variance, so cells the
predictor gets almost right (HUD, sky, menus) give the largest reward; raw values run 2-5e4.
Code: sili_quartz 1098f5b (ctl, floor, head), ba1bb29 (head2). Data: Bee `~/results_data/energy_efx2`
(health card, loops, wide, trap report; trainer-log thirds from `~/runs/tlog_efx.py`).

| run | what changes from ENL33FN |
|---|---|
| EFX_ctl | nothing (rerun of ENL33FN on 1098f5b) |
| EFX_floor | `--noop-dev-floor mean`: per-cell variance floored at its frame mean |
| EFX_head | `--critic-effect`: effect reward gets its own critic head; bug: raw reward (~4e4) fed to the head |
| EFX_head2 | `--critic-effect` with the reward standardized first (`RewardMix.standardize`) |

Health card and traps:

| run | pred/copy 1st → last third | pr | traps | escaped | median escape s | median trap s 1st / 2nd half | frustration in / out of traps | twitches in traps |
|---|---|---|---|---|---|---|---|---|
| ENL33FN | 2.12 → 2.56 | 37.9 → 41.7 | 20 | .75 | 3.7 | 61 / 9.2 | .13 / .06 | 9 |
| EFX_ctl | 2.02 → 1.35 | 39.5 → 34.2 | 30 | .77 | 2.9 | 4.8 / 5.4 | .14 / .09 | 7 |
| EFX_floor | 1.63 → 4.75 | 40.4 → 39.7 | 15 | .33 | 67.5 | 120 / 120 | .25 / .05 | 41 |
| EFX_head | 19.7 → 19.6 | 40.2 → 37.5 | 17 | .24 | 56.0 | 120 / 120 | 0 / 0 | 1 |
| EFX_head2 | 1.61 → 7.25 | 35.0 → 32.9 | 18 | .33 | 24.0 | 120 / 120 | .06 / .10 | 11 |

Behaviour (wide):

| run | keys | action entropy | no-op share | trap share | play min | mined/h | picked/h | metres/h | deaths/h | pauses/h |
|---|---|---|---|---|---|---|---|---|---|---|
| ENL33FN | 51.5 | 4.85 | 0 | .10 | 77.5 | 42.6 | 7.7 | 318 | 1.5 | 76 |
| EFX_ctl | 55.0 | 4.65 | 0 | .16 | 80.6 | 14.2 | 3.0 | 561 | 1.5 | 310 |
| EFX_floor | 45.0 | 4.68 | .002 | .23 | 104.4 | 3.4 | 0 | 295 | 2.3 | 5 |
| EFX_head | 10.0 | 1.51 | .20 | .27 | 101.7 | 18.9 | 6.5 | 55 | 0 | 2 |
| EFX_head2 | 53.5 | 4.48 | 0 | .24 | 90.5 | 25.8 | 5.3 | 469 | 0.7 | 14.5 |

Trainer log, median per third (pred/copy here is the median of the per-row ratio, not the health card's
ratio of medians; frustration and grad-norm columns are row counts over the whole run):

| run | raw effect reward | energy head EV | effect head EV | entropy | grad norm | frustrated rows | grad norm > 1e3 |
|---|---|---|---|---|---|---|---|
| ENL33FN | 25k / 36k / 32k | .98 / .89 / .88 | – | .89 / 1.85 / 1.40 | 270 / 354 / 485 | 64 (5%) | 169 |
| EFX_ctl | 23k / 41k / 35k | .97 / .95 / .94 | – | 1.19 / 1.21 / 1.47 | 310 / 466 / 456 | 70 (6%) | 178 |
| EFX_floor | 21k / 24k / 24k | .98 / .96 / .84 | – | .96 / 1.22 / 1.20 | 421 / 384 / 689 | 92 (8%) | 247 |
| EFX_head | 29k / 45k / 48k | .87 / −.09 / −.34 | −7.2 / −15.7 / −12.9 | .45 / .41 / .36 | 8e6 / 1.3e7 / 1.4e7 | 0 | 1332 (all) |
| EFX_head2 | 30k / 34k / 38k | .99 / .94 / .67 | .96 / .96 / .78 | .69 / 1.20 / 1.45 | 391 / 566 / 864 | 220 (18%) | 277 |

EFX_head2's standardized effect reward stays near zero (median −0.18 / 0.10 / 0.10). Its frustrated rows by
third: 84 / 97 / 39 (EFX_ctl 13 / 32 / 25).

### Observations (no verdict)

- The control reproduces ENL33FN's escapes (.77 vs .75, median escape 2.9 s vs 3.7 s) and improves prediction
  over copy across the run (2.0 → 1.35). It pauses (opens menus) 310 times an hour (ENL33FN 76).
- Flooring the divisor stops the raw reward from growing (21-24k) and removes the pausing (5/h), but
  escapes fall to .33, traps time out at 120 s in both halves, and pred/copy rises to 4.75.
- With the bug, the raw reward in the critic head drove the gradient norm to ~1e7: the energy head's
  explained variance went negative, frustration never fired, and the actor collapsed (entropy .4, 20% no-ops).
- Standardizing fixes the gradient (median grad norm 391-864) and both heads fit early (EV .96-.99),
  but both heads' EVs fall in the last third (.67 / .78). Frustration fires most of any run (18% of rows),
  but more often outside traps than inside (.10 vs .06). Escapes stay at .33 (median 24 s) and pred/copy
  rises to 7.25. Pausing drops to 14.5/h; it mines and moves more than the floor run.
- Both changes that cut the pausing (floor, own head) also cut escapes, which fits the reading that the
  reward for changing well-predicted cells (menus, HUD) is what teaches Esc.
- One seed per arm.

### Decision (user, 2026-12-20)

- The control wins: floor + frustration + effect reward, with the plain variance divisor and the effect reward
  in the mixed reward (no floor, no own critic head). The menu-opening the fixes removed is the curiosity
  being studied, and removing it cost trap escapes.
- No NaN/Inf in any trainer log. EFX_ctl's pre-clip gradient norm is flat (median 310 / 466 / 457; ENL33
  without the effect reward 173 / 176 / 150), kept bounded by the variance clamp (1e-6), the reward
  mix's per-drive standardization and the global clip at 1.0.
- Open, for longer runs: the reward mix's running statistics never forget, so one outlier can mute the
  effect reward for the rest of the run; expected fix is resetting or decaying them at sleep annealing.
  The critic loss rises over the run (median 1.2 → 2.95) while its explained variance holds (.94); cause
  unknown.
