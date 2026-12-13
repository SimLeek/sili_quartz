# Interestingness of the dark-room runs: being, acting, observing (2026-12-11)

**Question (user).** "Would I want to be this model?" Interesting means surprise relative to an
observer's model without collapsing into noise. Does our training make the model more interesting, and
is that the same for being the model (its activity), acting like it (its actions) and observing it (what
it shows)? The user expected the dark-room models' interiors to be interesting (energy + the KL priors)
while their actions are not.

**Measure.** Per quarter of a run, over a symbol sequence in time: h = H(next | previous), the entropy rate
(surprise per step), and E = I(previous ; next) minus its mean over 20 shuffles (structure; the shuffle
removes estimator bias), in bits. Interesting needs both: a constant process has (0, 0), a loop (0, E),
noise (h, 0). Proved in `bend_proofs/interestingness` (16 laws, `--check-only`): only a process with
h > 0 and E > 0 is interesting; structure alone (E) prefers loops, surprise alone (h) prefers noise,
prediction alone (the tether) prefers a dark room or a loop, drive reduction sums to zero over any cycle,
and KL + drive on static input give a long rich loop: structure without surprise. Tool:
`tools/probes/interest_probe.py`.

- **Acting:** one symbol per decision, coarse mouse (per axis 0, +-small, +-large) x the key set pressed.
- **Observing:** no / small / large change between consecutive frames (16x9 thumbnails), large changes
  tagged with their scene cluster, so stillness and slow drift are not structure.
- **Being:** runs of 40 consecutive decisions replayed through a checkpoint; per layer group (8 groups,
  input g0 to output g7) the state at each turn's end, projected and clustered on one alphabet shared by
  all checkpoints. The same 6 gameplay and 6 menu segments for every checkpoint.

## Acting and observing (h / E, bits per step, by quarter)

| run | acting Q1 | Q2 | Q3 | Q4 | observing Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|---|---|---|---|
| L_CMB | 2.96/1.05 | 1.90/1.42 | 3.68/0.70 | 2.92/0.09 | 1.90/1.06 | 0.87/0.85 | 1.21/0.33 | 0.46/0.13 |
| L_CMB_noAQ | 2.71/1.59 | 1.79/1.19 | 0.40/0.01 | 1.66/0.48 | 1.47/1.11 | 0.00/0.00 | 0.00/0.00 | 0.01/0.00 |
| FX1_io | 2.75/0.91 | 2.36/1.31 | 1.96/1.80 | 2.55/0.22 | 1.72/1.12 | 1.25/0.38 | 0.28/0.07 | 0.10/0.03 |
| FX2_cal | 2.91/1.16 | 2.86/1.59 | 2.02/0.87 | 1.83/0.00 | 1.54/0.77 | 1.16/0.83 | 0.02/0.00 | 0.11/0.17 |

## Being: L_CMB_noAQ's checkpoints (h / E per layer group)

| checkpoint | frames | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 |
|---|---|---|---|---|---|---|---|---|---|
| base | play | 0.88/0.67 | 0.86/0.68 | 1.40/0.28 | 1.19/0.13 | 1.27/0.57 | 1.47/0.27 | 1.63/0.26 | 1.35/0.24 |
| base | menu | 0.23/-0.01 | 0.23/-0.01 | 0.23/-0.01 | 0.28/0.81 | 0.60/0.36 | 0.37/-0.02 | 0.27/-0.01 | 0.21/0.86 |
| step 461 (32 min) | play | 0.74/0.34 | 0.65/0.18 | 0.23/-0.01 | 0.27/-0.01 | 0.23/-0.01 | 0.23/-0.01 | 0.23/-0.01 | 0.23/-0.01 |
| step 461 | menu | 0.23/-0.01 in every group | | | | | | | |
| step 946 (62 min) | play | 0.99/0.62 | 0.98/0.68 | 1.07/0.89 | 1.07/0.88 | 0.72/0.42 | 0.97/0.67 | 0.99/0.63 | 1.13/0.53 |
| step 946 | menu | 0.21/0.86 | 0.19/1.37 | 0.21/0.86 | 0.53/1.07 | 0.39/1.19 | 0.49/0.99 | 0.57/0.91 | 0.53/1.12 |
| step 1402 (92 min) | play | 0.77/0.30 | 0.55/0.57 | 0.65/0.42 | 0.61/0.48 | 0.63/0.49 | 0.56/0.59 | 0.56/0.57 | 0.65/0.49 |
| step 1402 | menu | 0.21/0.61 | 0.21/0.86 | 0.21/0.61 | 0.28/0.55 | 0.21/0.61 | 0.21/0.61 | 0.21/0.86 | 0.32/0.74 |

0.21-0.23 / -0.01 is the floor: the state did not change within a segment (the h left is from the
boundaries between segments).

## What the numbers show

1. **The views separate.** The observing view reads every dark-room quarter as about (0, 0). Acting can
   be structured while the screen is flat (FX1 Q3: E 1.80 acting, 0.07 observing) or noise-like (L_CMB Q4,
   FX2 Q4: h about 2-3, E about 0).
2. **The dark-room interiors have structure, not surprise** (the user's expectation, and the KL + drive
   laws). At steps 946 and 1402 on menu frames every group has low h (0.2-0.57) and clear E (0.55-1.37):
   the structured, low-surprise region of a rich loop, not a dead interior. The base model on the same menu
   frames is flat in 5 of 8 groups.
3. **On gameplay frames the trained interiors are interesting** (h and E both clearly above 0 at 946 and
   1402): being this model could be interesting, acting like it is not.
4. **The entry into the dark room coincides with a flat interior.** At step 461, right as the agent went
   into the menu (minute 32), groups 2-7 are flat even on gameplay frames; by step 946 the interior has
   more structure than at base. One checkpoint: a lead, not a result.

## Limits

6 segments of 40 decisions per class: per-group values are noisy. The being view was measured without h3
(the entropy rate on a 3-step history), which separates a long loop (h3 well below h) from real surprise;
the menu interiors' low h with high E reads as loops, but h3 would confirm it. Run data (not committed):
Bee `~/results_data/being_noAQ.jsonl`.

## What it changed

No current objective rewards interestingness (the laws). The candidate is learning progress of a
self-predictor (`bend_proofs/learning_progress`: 0 for a dark room and for noise, paid once per new
learnable structure, cannot be farmed, and costs before it pays). Queued as two arms, one piece each
(user, KISS): PG1_pred (FX4 + `--reward ...,progress`) and PG2_pred_critic (PG1 + progress on its own
critic head, `--progress-gamma` from PG1's measured learning time).

## Correction (2026-12-13, PR #8 review)

- **Being view: biased h.** Segments were joined with never-repeating separator symbols, and each one adds
  singleton pairs: on a constant process that reads h > 0.1 bits. The per-group h above is biased up (by an
  amount that grows with the number of segments), and E down. The probe now counts within segments only;
  the being numbers here need a rerun before they are compared with anything.
- **Acting view: h3 is not valid.** The acting alphabet is 477 symbols (6.5 bits per decision); at depth 3
  the plug-in estimate collapses toward 0 on any sequence of this length, shuffled or not (it fails the
  probe's iid-shuffle check). The acting h3 values, and the reading "acting h3 << h: short action loops"
  (also in later round reports), were that collapse, not loops. With a 16-symbol coarse alphabet the PG runs
  show no near-deterministic or near-constant 90 s windows; the dark-room run CMB_noAQ shows 43%
  (bend_proofs/interestingness/README.md, "The open quadrant").
- The observing view (19 symbols) passes the check at quarter length, depth 3.
