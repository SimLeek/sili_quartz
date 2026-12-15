# Trap ranking probe: which reward would rank the escape actions (2026-12-15)

Offline probe on the simulated death screen (`sili_quartz/streaming/sim_screen.py`).
No Minecraft or robonet involved, so the 2026-12-15 control-loss bug does not touch it.
Data: Bee `~/results_data/trap_ranking.jsonl` (v1), `~/results_data/trap_ranking2.jsonl` (v2).
Code: v2 with the history arms is `history/tools/probes/trap_ranking2.py` (parked, user 2026-12-15);
`tools/probes/trap_ranking.py` now runs v2's action pool with the prediction form and policy only.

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
