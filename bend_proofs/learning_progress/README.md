# Learning progress of a self-predictor as the reward for "interesting"

Question (user, 2026-12-11): KL + drive give the interior structure but not surprise on static input
(`../interestingness`, laws 12-16), and a long loop looks like surprise over a short window. Could a
predictor of the agent's own next state, its surprise, be the reward? Self-prediction *error* is maximal
for noise (energy's noise: a Boltzmann brain; the noisy TV), so the candidate is learning progress: the
fall in the predictor's error (Schmidhuber's compression progress, Oudeyer's learning progress).

**The predictor, run inside the proof:** order-1 counting over binary symbols. After x it predicts the
symbol that has followed x more often so far (ties: 0), then counts the pair. Errors per 12-step window.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 17 check, ~11 s; false variants (a dip of 9
instead of 8; law 12's 13 -> 14) fail).**

| process | errors per window | progress |
|---|---|---|
| constant (a dark room) | 0, 0, 0 | 0 forever (law 1) |
| 0011.., noise to this predictor | 9, 9, 9 | 0 forever: no Boltzmann brain (law 2) |
| loop 0101.. | 1, 0, 0 | once, then 0 (law 3) |
| sticky chain 000111.. | 5, 4, 4 | once, then 0; the 4 that remain are its surprise (law 4) |
| chain, then the loop at step 36 | 5, 4, 4, **12**, 1, 0 | +1, 0, **-8**, +11, +1 (laws 5, 6) |

**What follows.**

1. **It does not reward being in a state, interesting or not**: once learned, staying anywhere pays 0
   (laws 1-4). It rewards moving on to new learnable structure, the opposite of a dark room, and pays
   nothing for noise.
2. **It cannot be farmed** (law 7): progress telescopes, the falls equal the rises plus the first window's
   error minus the last's; the total is what the predictor learned. Un-learning and re-learning in a
   cycle gains nothing.
3. **New structure costs before it pays** (laws 5, 6): -8 one window before +11. An agent whose credit
   horizon is shorter than learning takes sees mostly the cost and avoids new structure: a dark room
   again, through myopia. So the predictor arm needs a credit horizon at least as long as learning takes,
   and where it cannot be that long, a critic has to carry the delayed payoff: that is the critic +
   predictor arm's reason to exist (user: each piece in its own test, KISS).

What counts as noise is relative to the predictor: 0011.. is a period-4 loop to an order-2 predictor. The
agent's self-predictor (next turn's per-layer state from this turn's, in the tether's column form) sets
that boundary in practice.

## Is a penalty for zero progress needed to leave a learned stable region? (laws 8-14)

Learning progress is 0 in a learned region, so nothing pushes the agent out; question (user): would a
negative reward at zero progress help? Values per window, with the switch sequence of laws 5-6 (-8, +11, +1,
then 0): staying is worth -b / (1 - gamma) with a zero-progress penalty b; switching
-8 + 11 gamma + gamma^2 - b gamma^3 / (1 - gamma). The sequence is computed by the predictor in the proof;
the value algebra is derived by hand (checked with exact fractions) and the laws check the resulting
inequalities.

| setting | stays or leaves | law |
|---|---|---|
| a flat penalty on every step | no change at all: every value shifts by c / (1 - gamma) | 8 |
| gamma = 0 (myopic) | leaves only if b > 8, the size of the dip | 9 |
| gamma = 1/2, no penalty | stays (switching is worth -9/4) | 10 |
| gamma = 1/2, penalty b | leaves if b > 9/7 (b = 2 leaves, b = 1 stays) | 11 |
| gamma = 3/4, no penalty | leaves (switching is worth +13/16) | 12 |
| threshold, no penalty | gamma between 2/3 and 7/10 per window (about 0.685; per step about 0.969, a ~32-step horizon) | 13, 14 |

**So the penalty is not needed if the critic's horizon covers the learning time**, which is what
PG2_pred_critic's `--progress-gamma` (from the measured learning time) does. A zero-progress penalty does the
same job for a short horizon, but has to be sized against the dip and also pushes the agent off learned,
useful states; a flat penalty does nothing. A boredom arm is only worth running if PG2 still stagnates.
