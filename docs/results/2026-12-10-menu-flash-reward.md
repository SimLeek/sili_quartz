# Menu flashes and their reward: N1 vs AQ (and R1)

2026-12-10. Runs: N1, N1_n2, N1_n3 (the 2026-12-08 defaults), AQ, AQ_n2, AQ_n3 (N1 + action-aware query
slots, `--query-pool 2`; same commit f60619b, same flags otherwise), R1 (older code 6af2078: interoception, no
critic, per-call setpoint, no KLs, no wake gradient, no step meter). Every run is 2 h.

**Verdict (user):** action-aware prediction (AQ) does its job. It moves reward away from rapid menu
toggling, a self-rewarding tic (like an animal rewarding itself by blinking fast) that would hurt
nearly every task. Held menus pay more than regular play in every model. That is expected: regular play
gets few tree blocks and keeps falling into holes and dying. AQ counts as a success.

## Measures

- **Flash:** a menu (inventory or pause) opened and closed between two frames that both show play
  (`tools/behavior_stats.py menu_flashes`; frames classified per replay JPEG). Now a column in
  `tools/report.py`.
- **Window reward:** in window mode the trainer logs one `reward_mean` per step, over a window of 6
  decisions ending at `decision_end`. Each window is grouped as one of:
  - *flash*: it contains a flash;
  - *menu, no flash*: a menu frame but no flash;
  - *play*: neither.
  z = (group mean − the run's mean) / the run's standard deviation over windows. Only the total reward is
  logged per window, with no split into energy and novelty.

## Raw results

Flash rate over the whole run:

| run | flashes/min | inventory / pause | E presses/min | multi-press bursts/min |
|---|---|---|---|---|
| N1 | 0.283 | 8 / 26 | 1.117 | 0.48 |
| N1_n2 | 0.500 | 30 / 30 | 2.442 | 0.63 |
| N1_n3 | 0.492 | 27 / 32 | 2.067 | 0.73 |
| AQ | 0.742 | 50 / 39 | 1.875 | 0.90 |
| AQ_n2 | 1.208 | 72 / 73 | 2.784 | 1.15 |
| AQ_n3 | 1.417 | 81 / 89 | 3.334 | 1.23 |
| R1 | 3.067 | 199 / 169 | 4.359 | |

Window reward by group, as n, mean and z:

| run | flash | menu, no flash | play |
|---|---|---|---|
| R1 | 18, −0.39, +0.22 | 66, −0.43, +0.18 | 378, −0.65, −0.04 |
| N1 | 0, –, – | 117, −1.38, −0.05 | 364, −1.31, +0.02 |
| N1_n2 | 9, −0.28, +0.80 | 115, −1.33, −0.15 | 357, −1.13, +0.03 |
| N1_n3 | 9, −0.41, +0.72 | 136, −0.93, +0.25 | 360, −1.32, −0.11 |
| AQ | 6, −1.18, −0.00 | 46, −0.38, +0.71 | 397, −1.27, −0.08 |
| AQ_n2 | 14, −1.25, −0.00 | 69, −0.97, +0.25 | 355, −1.30, −0.05 |
| AQ_n3 | 19, −0.79, +0.28 | 56, −0.18, +0.84 | 353, −1.25, −0.15 |

Mean z per model:

| model | flash | menu, no flash | play | flash − play | menu − play |
|---|---|---|---|---|---|
| N1 (2 seeds with flash windows) | +0.76 | +0.02 | −0.02 | +0.78 | +0.04 |
| AQ (3 seeds) | +0.09 | +0.60 | −0.09 | +0.18 | +0.69 |
| R1 (1 seed) | +0.22 | +0.18 | −0.04 | +0.26 | +0.22 |

Over time, per 30-minute quarter:

| run | flashes/min, Q1 → Q4 | menu-frame share, Q1 → Q4 |
|---|---|---|
| N1 | 0.77, 0.27, 0.00, 0.10 | 0.12, 0.28, 0.32, 0.11 |
| N1_n2 | 1.33, 0.67, 0.00, 0.00 | 0.17, 0.28, 0.03, 0.35 |
| N1_n3 | 1.23, 0.63, 0.10, 0.00 | 0.18, 0.07, 0.00, 0.88 |
| AQ | 0.33, 1.60, 0.67, 0.37 | 0.14, 0.15, 0.03, 0.00 |
| AQ_n2 | 1.27, 1.83, 1.03, 0.70 | 0.22, 0.10, 0.00, 0.26 |
| AQ_n3 | 1.47, 2.20, 1.23, 0.77 | 0.17, 0.10, 0.12, 0.00 |
| R1 | 1.47, 4.33, 4.07, 2.40 | 0.16, 0.10, 0.08, 0.15 |

## Reading

- **N1 vs AQ isolates one change: prediction after the action.**
  - AQ's reward pays for held menus (+0.69 over play; the seeds run +0.33 to +1.07 against N1's −0.20
    to +0.39) and barely pays for flashes (+0.18, against N1's +0.78).
  - A held menu is the most predictable outcome of pressing E. A flash breaks the prediction.
- **Flashing is roughly neutral for AQ, not punished.** It declines slowly from a peak in the second
  half-hour, to about half by the last, and is still falling at 2 h.
- **N1 stops flashing within an hour.** Two of its seeds then sit in menus at the end (88 % and 35 % of
  frames in the last half-hour). AQ ends with 0–26 %.
- **Statistics.** Each run gives ~430–500 windows over 2 h, so within-run contrasts have usable n,
  including R1's single seed. Between-run spread is still large, so model-level differences rest on 3
  seeds. Neighbouring windows overlap, which makes the effective n smaller than the window count.

## Next

Log the reward per transition, split into energy and novelty. The per-turn learner scores every turn
(about 10× the samples), which would show which part carries the menu effect.
