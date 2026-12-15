# A trap that takes several steps to leave needs a per-action effect reward; uniform twitches alone are exponentially slower

Question (user, 2026-12-14): can we prove that an empowerment signal is needed to get out of multi-step
traps, even with a one-turn credit horizon, and that an explorer trained on it is much faster? On the
death screen, Tab (or the mouse) highlights Respawn: the screen changes and the model's state changes.
From there, Enter or a click leaves. In both states many keys change something and many change nothing.
Twitches (energy forced firing from frustration and the tonic floor) keep firing actions at random. A
reward for actions that change the input lets the policy keep the ones that did.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 3 check. Two false variants fail: the closed
form with x^L in place of x^(L+1), and the restart equation with a wrong pick costing x E' in place of
k E'.)**

1. **`restart`**: Esc(x, L+1) = x (Esc(x, L) + 1) is the expected number of picks to make L right picks
   in a row, when each pick is right with chance 1/x and a wrong pick undoes the progress (first-step
   analysis: x E' = x (E + 1) + (x - 1) E').
2. **`adds_power`**: Esc(x, L) = x + x^2 + ... + x^L.
3. **`pow_split`**: (e m)^L = e^L m^L.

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

**Why the effect, and not surprise or novelty.** A trap recurs: the agent sees the death screen over and
over. Prediction error falls as the tether learns that the highlight follows Tab. Count or episodic
novelty falls with each visit. Either one decays geometrically, so it delivers a bounded total
(`../escape_drive` law `geo_sum`), the same reason frustration alone cannot hold the agent out of a
trap. The effect itself is a property of the screen's dynamics, I(action; next input | state). It stays
positive under a perfect predictor however often the state recurs. This is also why the gate is "the
tether meets or beats copy" and not "the tether is still surprised".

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
