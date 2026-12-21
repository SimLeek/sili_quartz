# A trap that takes several steps to leave needs a per-action effect reward; uniform twitches alone are exponentially slower

Question (user, 2026-12-14): can we prove that an empowerment signal is needed to get out of multi-step
traps, even with a one-turn credit horizon, and that an explorer trained on it is much faster? On the
death screen, Tab (or the mouse) highlights Respawn: the screen changes and the model's state changes.
From there, Enter or a click leaves. In both states many keys change something and many change nothing.
Twitches (energy forced firing from frustration and the tonic floor) keep firing actions at random. A
reward for actions that change the input lets the policy keep the ones that did.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 4 check. Three false variants fail: the closed
form with x^L in place of x^(L+1), the restart equation with a wrong pick costing x E' in place of k E',
and law 4 with e^2 in place of e (e + 1).)**

1. **`restart`**: Esc(x, L+1) = x (Esc(x, L) + 1) is the expected number of picks to make L right picks
   in a row, when each pick is right with chance 1/x and a wrong pick undoes the progress (first-step
   analysis: x E' = x (E + 1) + (x - 1) E').
2. **`adds_power`**: Esc(x, L) = x + x^2 + ... + x^L.
3. **`pow_split`**: (e m)^L = e^L m^L.
4. **`no_repeat`**: 2 (1 + ... + e) = e (e + 1). Trying the e options in a state once each finds the
   right one at (e + 1) / 2 on average; drawing with replacement takes e.

**What follows.** A trap has A actions per step, e of which change the screen, so m = A / e. Uniform
twitches spread over x = A = e m and wait at least (e m)^L picks (laws 1-2). An explorer whose policy
keeps only the actions that changed the screen spreads over x = e and waits e + ... + e^L <= L e^L. The
ratio is at least m^L / L (law 3): exponential in the trap's length L.

| trap | uniform twitches (x = A) | effect-trained (x = e) |
|---|---|---|
| general, wrong pick undoes progress | A + ... + A^L | e + ... + e^L |
| A = 71 twitch columns, e = 4, L = 2 | 5,112 picks (about 20 h at the tonic floor's 4.3 twitches a minute) | 20 picks |
| wrong picks change nothing (no undo) | L A | L e: only m times faster, not exponentially |

**Why it works with a one-turn horizon.** Each step's reward is that step's own effect on the next
input. The Tab that highlights the button is paid for the highlight, and the Enter is paid for the
respawn. No step waits for credit from a later one. A reward only for escaping needs a credit horizon of
at least L to reach the first step.

**Effect is required; surprise is an addition (user, 2026-12-14).** The reward is the effect term,
optionally plus a surprise term; it is not a choice between them. A trap recurs: the agent sees the death
screen over and over. Prediction error falls as the tether learns that the highlight follows Tab, and
count or episodic novelty falls with each visit. A term that decays geometrically delivers a bounded
total (`../escape_drive` law `geo_sum`), so it cannot be the part that holds the escape. That is the same
reason frustration alone cannot. The effect itself is a property of the screen's dynamics,
I(action; next input | state), and stays positive under a perfect predictor however often the state
recurs. The estimator's gate follows from the same law, not from prediction quality: if within a trap
state its reward rates effective actions above ineffective ones with rates TPR and FPR, the explorer's
pick succeeds with probability TPR / (e TPR + (A - e) FPR) instead of 1/A, a gain g per step and g^L per
trap. It helps exactly when TPR > FPR; a perfect ranking gives g = m.

**When to gate the prediction (law 5, user 2026-12-15).** The probe-form reward sums over predicted cells.
A cell adds signal b (how its predicted change covaries with the real change) and noise w (its error
variance); with Gaussian noise the ranking of effective over ineffective actions improves with the summed
SNR a^2 / V, and the trap gain g with it. Law 5, (a + b)^2 V = a^2 V + (2ab + b^2) V, gives the gate:
a cell raises the SNR iff 2abV + b^2 V > a^2 w. Not "the cell beats copy": a cell whose error is far
above copy's still helps when its b / w is above about half the set's a / V, and a cell with b <= 0
never does. Taken in order of b / w, cells join until the inequality fails. The Gaussian step (SNR to
ranking error) is an assumption outside Bend's naturals; `history/tools/probes/trap_ranking.py` measures g with
all cells, b > 0 cells, this gate, and the beats-copy cells, on the simulated death screen.

**What the surprise addition can add (law 4).** Rewarding the surprise of the action just taken makes the
policy try (state, action) pairs whose outcome it has not learned yet, and stop once it has. That is
"what have I not tried here", learned one step at a time. At best it turns the effect-trained explorer's
draw with replacement among the e effective actions into trying each once. That saves a factor below 2
per step, so at most 2^L over the trap, against m^L for the effect term. Output energy during frustration
already forces output neurons that have been under-used, a kind of "untried" selection, but over time
rather than per state. Whether the per-state version beats it is open; the probe for that is the repeat
rate in `TODO_intrinsic_rl.md`.

**What these laws assume, and what they do not prove.**
- Eventual escape is already guaranteed by the tonic floor (`../escape_drive`). These laws are about
  the RATE of escape, not whether it happens.
- The effect-trained explorer is modelled as uniform over the e actions that change the screen. Some
  of those are wrong: Tab moving the highlight on to "Title Screen", the mouse moving off the button.
  They count in e and they undo progress. Enter's larger effect may lift its share above 1/e, which
  only helps.
- "Needed" is relative to the alternatives named here: a one-turn horizon, an escape-only reward, and
  rewards that decay with visits. It is not a theorem over every possible signal. It does say which
  property a signal must have: it must be per action, local in time, and not decay with visits.
- That makes the question which estimator to use, not whether to have one. The candidate arms all
  estimate the same quantity and differ only in the state they condition on: kNN over a middle layer,
  over an NGU/E3B inverse-dynamics embedding, or over a bisimulation embedding. For NGU, only its
  embedding fits; its episodic-novelty bonus is a visit-decaying reward of the kind ruled out above.
