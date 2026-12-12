# Interestingness: what it is, and which objective prefers it

Question (user, 2026-12-11): "would I want to be this model?" is answerable. Interesting means holding
attention: high surprise relative to an observer's model, without collapsing into white noise. Does our
training make the model more interesting (and coherent), and if not, what has to change? The question
applies to three views of a run, which can differ (user): **being** the model (its activity over time),
**acting** like it (its action stream) and **observing** it (the screen stream it causes). A dark-room
model can have an interesting interior (energy plus the KL priors) and boring actions.

**The two quantities, per step of a process:**

- h = H(next | previous), the entropy rate: new information per step (surprise);
- E = I(previous ; next), lag-1 excess entropy: how much the past predicts the future (structure).

Constant processes, loops and noise sit on the edges of the (h, E) plane (Crutchfield & Feldman's
complexity-entropy plane). Interesting needs **both** h > 0 and E > 0.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 16 check; false variants (law 7's gap 295 -> 296,
law 16's state 10 -> 0) fail).** Exact whole-number forms for a cyclic sequence of N steps with pair counts n_xy:
exp(N E) = N^N prod n_xy^n_xy / (prod n_x^n_x prod n_y^n_y), exp(N h) = prod n_x^n_x / prod n_xy^n_xy.

| process | h | E | laws |
|---|---|---|---|
| constant `00` (a dark room) | 0 | 0 | 1, 2 |
| noise, every pair once | log 2 (the binary maximum) | 0 | 3, 4 |
| loop `01` (menu flashing) | 0 | log 2 | 5, 6 |
| sticky chain `000111` (structure) | between 0 and log 2 | > 0 | 7, 8, 9 |

Only the chain is interesting. What each objective prefers:

- **Structure alone** (maximize E, predictive information) prefers the loop to the chain (law 10): it
  rewards loops. That is a second reason A1 failed, besides its estimator measuring correlation across
  tokens rather than over time.
- **Surprise alone** (novelty, maximize h) prefers noise to the chain (law 9): the noisy TV.
- **Prediction alone** (the tether: the best predictor's log-loss is h) is lowest for the constant process
  and the loop (laws 2, 6): it prefers a dark room or a loop.
- **Drive reduction** sums to zero over any cycle (law 11): it prefers no repeating regime over another.
  It is a component, not an objective (user): paired with sparsity it spreads representations and breaks
  constant states.

**So no current term rewards interestingness.** The setup has coherence terms (tether, the energy
setpoint) and a novelty term, each of which a degenerate regime maximizes. The target is both at once,
for example: maximize E subject to h above a floor. Reward it on the model's own activity over time
(**being**), tied to the world by the tether, and through actions to what it shows (**acting**,
**observing**), so an interior cannot become interesting by ignoring the world.

**Does KL + drive make the interior interesting? Structure yes, surprise no (laws 12-16).** With constant
input, energy is an integrator: each token adds drive - cost |x| and the neuron fires and resets at the
limit, a deterministic cycle (laws 12, 13: a period-4 loop that repeats exactly). Drive breaks constant
states into loops. The KL priors make neurons differ, so their periods differ (law 14: period 5), and the
pair's joint state repeats only after lcm(4, 5) = 20 tokens (laws 15, 16): diverse neurons make one long
joint loop, E ~ log(joint period), a rich interior. But any deterministic dynamics on static input has
h = 0 however long its period: surprise has to come from new input (the world, through actions) or from
energy's noise, which is unstructured (law 4). A dark-room interior is a rich, long-period loop.

Measurement caveat: over a window shorter than the period, a long loop looks like surprise. The entropy
rate has to be estimated on longer histories (h(k) = H(next | previous k)): a loop's h(k) falls to 0 once k
reaches its period, an interesting process's does not.

**Measurement.** The same (h, E) per quarter of a run, for each view, with a shuffled baseline subtracted
from E (estimator bias): the action stream from `actor.jsonl`, the screen stream from the replay frames,
and the per-layer hidden states replayed through each checkpoint.
