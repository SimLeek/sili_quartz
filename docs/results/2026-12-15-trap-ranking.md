# Trap ranking probe: which reward would rank the escape actions (2026-12-15)

Offline probe on the simulated death screen (`history/sili_quartz/streaming/sim_screen.py`).
No Minecraft or robonet involved, so the 2026-12-15 control-loss bug does not touch it.
Data: Bee `~/results_data/trap_ranking.jsonl` (v1), `~/results_data/trap_ranking2.jsonl` (v2).
Code: v2 with the history arms is `history/tools/probes/trap_ranking2.py` (parked, user 2026-12-15);
`history/tools/probes/trap_ranking.py` now runs v2's action pool with the prediction form and policy only.

## Measures

- The explorer keeps the actions a reward rates above the state's mean.
- **g** is the ranking gain: P(an effective action | kept) / P(effective). An action is effective
  if the screen differs from a no-op. g > 1 iff TPR > FPR; a perfect ranking gives A/e.
- **right_gain**: the same ratio for the action that advances the trap (Tab/Enter on the keyboard path,
  moving onto Respawn or clicking it on the mouse path).
- A path's numbers multiply its two steps.
  - Keyboard path: start → focused.
  - Mouse path: above → hovering.

## Arms

- **tether_all** scores prediction by contrast: log N(real | own prediction) − log mean over the
  batch's predictions, using every cell.
- **tether_snr_gate** is the same reward on the cells that law 5 admits.
- **hist_<state>_<action>** is history-based. It uses a bank of (state, action, Δ screen) and scores
  log p(Δ|s,a) − log p(Δ|s), kernel-weighted over 48 state neighbours.
  - The state is read from layer 3, 10 or 18, from pixels, or from an inverse-dynamics head (invdyn).
  - Actions match by a hand-built vector (vec) or by the model's action-token reading (read).
- **policy** is the model's own log-prob, as a baseline.

## v2 (realistic actions)

- **Actions:** 203 per state, 83 canonical plus 120 taken from clean runs' logs. About 60% are effective.
- **Bank:** 200 states × 8 visits.
- **Ceiling:** g ≈ 2.6 on either path.

Each cell is g / right_gain over the path.

| arm | base, keyboard | base, mouse | A_n3 (2h tether-trained, step 667), keyboard | A_n3, mouse | T0_menu_bug (step 891), keyboard | T0, mouse |
|---|---|---|---|---|---|---|
| tether_all | 1.42 / 6.35 | 1.64 / 4.11 | 2.05 / 8.22 | 2.13 / 5.46 | 1.87 / 2.43 | 1.85 / 1.29 |
| tether_snr_gate | 1.47 / 7.33 | 1.91 / 5.57 | 1.76 / 6.88 | 1.93 / 4.72 | 1.45 / 3.38 | 1.77 / 2.02 |
| hist_L3_vec | 1.17 / 3.65 | 0.95 / 0.57 | 1.21 / 3.63 | 0.95 / 0.57 | 0.82 / 4.46 | 0.93 / 0.67 |
| hist_L10_vec | 1.03 / 0 | 0.93 / 0.49 | 0.99 / 0 | 0.93 / 0.54 | 1.01 / 0 | 0.94 / 0.48 |
| hist_L18_vec | 1.13 / 0 | 0.95 / 0.58 | 0.84 / 0 | 0.96 / 0.69 | 1.15 / 0 | 0.94 / 0.59 |
| hist_pixels_vec | 1.31 / 0 | 0.96 / 0.73 | 1.31 / 0 | 0.96 / 0.73 | 1.31 / 0 | 0.96 / 0.73 |
| hist_invdyn_vec | 1.66 / 0 | 0.93 / 0.48 | 1.08 / 0 | 0.93 / 0.48 | 0.74 / 0 | 0.93 / 0.53 |
| hist_*_read (range) | 0.39–0.98 / 0–0.74 | 0.83–0.96 / 0.44–0.70 | 0.17–0.55 / 0 | 0.62–0.96 / 0.22–0.69 | 0.10–0.53 / 0–0.80 | 0.89–0.97 / 0.44–0.81 |
| policy | 0.58 / 0.54 | 0.51 / 0.16 | 0.59 / 0.56 | 0.49 / 0.19 | 0.37 / 1.02 | 0.35 / 0.22 |

- **Right actions per state:** start 3, focused 10, above 12, hovering 21. The start state's
  right_gain rests on 3 actions.
- **Gate:** law 5 keeps 51–56 of the 60 cells.
- **Bandwidths:** the action-reading bandwidth came out at 0.0013 against 0.013 for the vector.
- **Inverse-dynamics head:** id_loss 0.014.

## v1 (canonical actions only, exact action match, k=600)

Trap g, keyboard / mouse:

| arm | base | A_n3 | T0_menu_bug |
|---|---|---|---|
| tether_all | 0.29 / 0.17 | 0.88 / 0.48 | 1.07 / 0.47 |
| tether law-5 gate | 0.36 / 0.19 | 1.11 / 0.31 | 0.70 / 0.40 |
| history L3 | 3.2 / 0.13 | 2.6 / 0.13 | 48 / 0.13 |
| history L10, L18, pixels | 48 / 0.14–0.26 | same | same |
| policy | 1.22 / 0.80 | 1.34 / 1.11 | 0.31 / 0.16 |

- v1's history numbers come from exact action identity: with k=600 of 3000 visits, the state reading
  made no difference.
- The real actor never repeats an exact action, so v2 replaced exact matching with similarity.

## Read

- **The tether ranks above chance on both paths at every checkpoint.**
  - It reaches about 80% of the log ceiling after 2 h of tether training (A_n3).
  - It ranks the right action 1.3–8× above its share.
  - With realistic actions, v1's below-1 tether goes away.
  - The law-5 gate does not beat all cells consistently here.
- **History with similarity matching is at or below chance.**
  - This holds for every state reading, including inverse dynamics, and every action match.
  - The read arms' near-zero bandwidth probably makes them exact-match again, which starves them.
  - The keyboard-path vec numbers above 1 rest on the 3-action start state.
- **The policy's ranking is below chance on every path.** It prefers non-effective actions.

## v3: rewards without counterfactual forwards (2026-12-15 evening)

Data: Bee `~/results_data/trap_effect.jsonl`; code `history/tools/probes/trap_ranking.py` at 2bc2ca2.
Same 203-action pool as v2 (a fresh draw of the 120 logged actions, so the tether rows differ a little from v2).

- **effect_noop**: log N(real | prediction after the action) − log N(real | prediction after the idle action).
- **effect_head**: the same with a no-action head (copy + MLP on the pre-action hidden state) as the baseline.
- **surprise**: −log N(real | prediction after the action).
- **noop_dev** = effect_noop + surprise = −log N(real | idle prediction).
- **+0.5surprise**: the effect term plus half the surprise.

Head fit (holdout error relative to the tether's): base 0.36, A_n3 0.40, T0 0.042.
Copying the last frame scores 0.27 / 0.33 / 0.021, so both the head and copy beat the action-conditioned tether.

### Path g / right_gain (ceiling g: keyboard 2.555, mouse 2.681)

| reward | base kb | base mouse | A_n3 kb | A_n3 mouse | T0 kb | T0 mouse |
|---|---|---|---|---|---|---|
| tether_all (counterfactual) | 1.62 / 4.29 | 1.68 / 3.10 | 2.20 / 2.93 | 2.25 / 4.82 | 1.77 / 0.61 | 1.99 / 2.46 |
| tether_snr_gate (counterfactual) | 1.75 / 2.62 | 1.90 / 3.95 | 1.82 / 1.38 | 1.99 / 4.28 | 1.46 / 0.71 | 1.88 / 3.50 |
| effect_noop | 1.53 / 2.78 | 1.16 / 0.90 | 2.12 / 0 | 1.54 / 0 | 1.67 / 0 | 1.25 / 0 |
| effect_head | 2.555 / 12.7 | 2.681 / 30.1 | 2.555 / 12.7 | 2.681 / 31.0 | 2.555 / 37.5 | 2.681 / 22.2 |
| surprise | 2.555 / 50.5 | 2.681 / 28.9 | 2.555 / 53.7 | 2.681 / 29.5 | 2.555 / 85.7 | 2.681 / 21.8 |
| noop_dev (idle effect + surprise) | 2.555 / 92.8 | 2.681 / 27.1 | 2.555 / 92.8 | 2.681 / 28.9 | 2.555 / 85.7 | 2.681 / 21.8 |
| effect_noop + 0.5 surprise | 2.555 / 52.0 | 2.681 / 28.3 | 2.555 / 18.5 | 2.681 / 27.1 | 2.555 / 85.7 | 2.681 / 22.2 |
| effect_head + 0.5 surprise | 2.555 / 12.8 | 2.681 / 33.1 | 2.555 / 12.8 | 2.681 / 33.1 | 2.555 / 37.5 | 2.681 / 22.2 |
| policy | 0.66 / 0.48 | 0.57 / 0.49 | 0.60 / 0.51 | 0.57 / 0.50 | 0.40 / 0.61 | 0.33 / 0.39 |

Every surprise-bearing form has FPR 0 in every state, so g sits exactly at the ceiling and stops separating them.
What still differs is TPR (the share of effective actions kept above the mean), base / A_n3 / T0:

| state | effect_noop | effect_head | surprise | noop_dev | tether_all |
|---|---|---|---|---|---|
| start | .47 / .48 / .49 | .84 / .84 / .86 | .53 / .46 / .29 | .29 / .29 / .29 | .47 / .49 / .53 |
| focused | .47 / .56 / .60 | .08 / .08 / .08 | .10 / .10 / .10 | .10 / .10 / .10 | .48 / .51 / .55 |
| above | .46 / .48 / .50 | .28 / .27 / .49 | .38 / .37 / .50 | .40 / .38 / .50 | .48 / .52 / .54 |
| hovering | .38 / .46 / .52 | .25 / .25 / .25 | .25 / .25 / .25 | .25 / .25 / .25 | .50 / .55 / .57 |

effect_noop's FPR: .20/.05/.19 (start), .26/.12/.25 (focused), .25/.12/.25 (above), .44/.36/.53 (hovering).

### Retry (LoRA on the input-side layers, one Adam step per try)

Means over tries, 1st / 2nd / 3rd+ try of a candidate. Surprise and effect_head in thousands of nats
(they carry a large constant; only differences within a row mean anything). The tiers mix candidates.

| ckpt, state | surprise eff | surprise ineff | effect_noop eff | effect_noop ineff | effect_head eff | effect_head ineff |
|---|---|---|---|---|---|---|
| base start | −169/−173/−178 | −167/−175/−179 | −6/−11/−4 | 32/−5/−1 | −51/−47/−42 | −55/−48/−43 |
| base focused | −162/−172/−176 | −175/−176/−181 | −13/−8/−1 | −3/4/−1 | 10/−7/−19 | −48/−47/−42 |
| base above | −171/−179/−180 | −177/−180/−181 | 5/−9/−6 | −5/0/−2 | −49/−41/−39 | −46/−43/−41 |
| base hovering | −149/−161/−179 | −174/−178/−180 | 30/7/−6 | −5/−5/−2 | 113/57/−39 | −48/−44/−42 |
| A_n3 start | −176/−180/−185 | −174/−182/−186 | −14/−12/−5 | 17/−7/−3 | −46/−43/−38 | −51/−44/−39 |
| A_n3 focused | −168/−177/−182 | −182/−183/−188 | −17/−6/−1 | −3/1/0 | 20/0/−13 | −44/−43/−38 |
| A_n3 above | −177/−186/−187 | −184/−187/−188 | 7/−8/−6 | −7/−2/−1 | −45/−37/−35 | −42/−39/−37 |
| A_n3 hovering | −152/−165/−185 | −181/−184/−187 | 19/9/−5 | −5/−4/0 | 134/71/−35 | −45/−41/−39 |
| T0 start | −184/−187/−189 | −184/−188/−190 | −16/−14/−4 | −2/−4/−1 | 4/4/8 | −44/−39/−38 |
| T0 focused | −173/−180/−184 | −187/−188/−190 | −3/0/3 | −1/−3/0 | 769/466/282 | −39/−39/−36 |
| T0 above | −184/−188/−189 | −188/−190/−191 | 5/−5/−5 | −3/−1/−1 | −5/1/5 | −69/−68/−67 |
| T0 hovering | −152/−166/−187 | −187/−188/−190 | 18/18/−7 | −5/−3/−4 | 2143/1371/93 | −47/−46/−44 |

### Read

- **Every surprise-bearing form ranks perfectly on this screen, including the idle-effect + surprise bet.** The cheap forms reach
  the g ceiling with no false positives. The counterfactual tether does not (1.5–2.3).
- **The reason is the probe, not the reward.** The death screen is static: an action that does nothing leaves
  the frame unchanged, so "surprised" and "effective" are the same thing here. Minecraft changes on its own
  (mobs, water, daylight), so this probe cannot test surprise's noisy-TV failure.
- **effect_noop alone is weak.** It is ±tens of nats while surprise gaps are ~10⁴, and it drifts to 0 on
  retry for effective and ineffective actions alike. The model's prediction barely depends on the action, so
  the idle forward predicts nearly the same frame. In the sums, surprise does all the ranking.
- **Which surprise form concentrates on the right action:** keyboard path, noop_dev 85.7–92.8 > surprise
  50.5–85.7 > the head forms 12.7–37.5. That lead comes from the start state, which has only 3 right actions.
  Mouse path: all within 21.8–33.1.
- **Breadth (TPR) is low for surprise.** It keeps about 10% of effective actions in `focused` and 25% in
  `hovering`, versus ~50% for the tether. The heavy tail sets a high mean. The head form keeps 84–86% at `start`.
- **Retry:** surprise fades for effective actions as law 4 assumes. The effective-minus-ineffective gap at
  `hovering` drops from 25–35k to 1–6k by the third try. effect_head on T0 fades more slowly, because the head's
  holdout variance is tiny and blows up its scale.
