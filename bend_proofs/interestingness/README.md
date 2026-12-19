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

Constant processes, loops and noise sit on the edges of the (h, E) plane (the excess-entropy form of the
complexity-entropy diagram, Feldman, McTague & Crutchfield 2008; the other form plots the statistical
complexity C_mu >= E against h, with the same corners). Interesting needs **both** h > 0 and E > 0.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 16 check; false variants (law 7's gap 295 -> 296,
law 16's state 10 -> 0) fail). Law 7's comment "dividing by 3^6" is shorthand: exp(6E) = 6^6 2^4 / 3^12 =
2^10 / 3^6, and 2^10 = 3^6 + 295 > 3^6.** Exact whole-number forms for a cyclic sequence of N steps with pair counts n_xy:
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
- **Drive reduction** sums to zero over any cycle: law 11 checks one cycle (5 -> 3 -> 4 -> 5, the falls
  equal the rises); the general statement is the telescoping identity, not machine-checked. It prefers no
  repeating regime over another.
  It is a component, not an objective (user): paired with sparsity it spreads representations and breaks
  constant states.

**So no current term rewards interestingness.** The setup has coherence terms (tether, the energy
setpoint) and a novelty term, each of which a degenerate regime maximizes. The target is both at once,
for example: maximize E subject to h above a floor. That objective is a proposal these laws motivate, not a
result they establish. What was run instead is learning progress (`../learning_progress`), which the PG
arms reward; the views below measure the runs (`docs/results/2026-12-11-interestingness-views.md`): the
models avoided the dark room, noise and constant repetition at the measured scale, with one-turn credit. Reward it on the model's own activity over time
(**being**), tied to the world by the tether, and through actions to what it shows (**acting**,
**observing**), so an interior cannot become interesting by ignoring the world.

**Does KL + drive make the interior interesting? Structure yes, surprise no (laws 12-16).** With constant
input, energy is an integrator: each token adds drive - cost |x| and the neuron fires and resets at the
limit, a deterministic cycle (laws 12, 13: a period-4 loop that repeats exactly). Drive breaks constant
states into loops. The KL priors make neurons differ, so their periods differ (law 14: period 5), and the
pair's joint state repeats only after lcm(4, 5) = 20 tokens (laws 15, 16): diverse neurons make one long
joint loop, E ~ log(joint period), a rich interior. That KL training makes periods differ is taken from
earlier results (observed, and shown outside these laws), not shown here. This integrator is finite-state
and deterministic on static input, so its h = 0 however long its period: surprise has to come from new
input (the world, through actions) or from energy's noise, which is unstructured (law 4; `energy_scan`
draws it independently of the input, by construction). The scope is this model: a chaotic recurrent
network could produce h > 0 on static input. A dark-room interior here is a rich, long-period loop.

Measurement caveat: over a window shorter than the period, a long loop looks like surprise. The entropy
rate has to be estimated on longer histories (h(k) = H(next | previous k)): a loop's h(k) falls to 0 once k
reaches its period, an interesting process's does not.

**Measurement.** The same (h, E) per quarter of a run, for each view, with a shuffled baseline subtracted
from E (estimator bias): the action stream from `actor.jsonl`, the screen stream from the replay frames,
and the per-layer hidden states replayed through each checkpoint. Quarters assume the process is roughly
stationary within each; `--windows W` gives sliding windows instead (`tools/probes/interest_probe.py`).

## The open quadrant (review 2026-12-13)

h > 0 and E > 0 at lag 1 is an open quadrant: a corner plus a little noise lands inside it. A period-4 loop
with 3% flips has h(1) = 0.38 bits and E(1) > 0.5, so lag 1 calls it interesting, while its h(4) is a tenth
of an iid process's (`tests/test_interest_probe.py`; numerical, not a Bend law: the exact identities need
numbers far past unary Nat). The discriminating statistic is the profile h(k) = H(next | previous k) for
k <= K, against the same estimate on the sequence shuffled (iid: true h(K) = H(1), E = 0), and E(K) =
H(K) - K h(K). h(k) cannot rise with k, so min over k <= K is h(K). A loop has h(K) near 0 next to the
shuffle's; noise has h(K) at the shuffle's and E(K) at its E; a loop hidden at lag 1 (0011..) has h(1) at
the noise level and h(K) near 0.

Two limits found on the runs:

- **Sample size.** Plug-in counts at depth k need about alphabet^(k+1) samples. The full acting alphabet
  (477 symbols, 6.5 bits) fails the check (a window's shuffle must recover 80% of H(1)) beyond lag 1 at
  every window length, quarters included, so the earlier "acting h3 << h: short action loops" was the
  estimator collapsing, not loops. A coarse acting alphabet (mouse moved, WASD, Space, a button: 16
  symbols) passes at 128-512 decisions, K = 2-3; the screen view (19 symbols) passes at quarters, K = 3.
- **What the runs show.** PG1 (2 runs) and PG2: no near-deterministic windows (coarse acting, 128-512
  decisions), no near-constant 90 s windows; the dark-room run CMB_noAQ: 43% near-constant (82% in its
  third quarter); twitch runs 3% (jumping while looking). Screen view at quarters: h(3) / h_iid ~ 0.45,
  E - E_iid 0.2-1.1 bits. So at 90 s and longer the PG runs are neither loops nor noise; bunny hops, as
  seen, are shorter than that or within one decision (a jump cycle fits in a decision's six 33 ms steps).
