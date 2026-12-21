# What's unusual here

This project departs from standard ML practice in many places, and the
standard habits are easy to fall back into. Each entry gives the choice made
here, the default it replaces, how well it is validated, and the trap: the
familiar thing that gets copied in by accident.

Read this before proposing a mechanism, loss, guard, probe or optimizer.
When a new approach is validated (or one listed here is overturned), update
this file in the same PR.

Track A's per-piece evidence (which pieces are required, kept off or
rejected, with the run tree) lives in
[energy-controller/track-a-required-pieces.md](energy-controller/track-a-required-pieces.md);
this file is the cross-project summary of the departures themselves.

Status words: **validated** (measured here, held up), **working bet**
(chosen and in use, not settled), **hypothesis** (proposed, being tested),
**planned**.

## Learning signals and health

**Energy is health, not a learning signal** (working bet).
Energy (forced firing / exhaustion of neurons, with a dose) keeps neurons in
a useful band and optimizer state healthy, paired with amortized health
metrics. The behaviour itself is learned from a separate objective.
Evidence: fixed-dose energy held perplexity ~78 over 10 self-trained
generations, where the model otherwise collapses; energy forced firing plus
WeightRenorm reversed rank collapse, which turned out to be purely
directional (columns rotating into alignment, norms unchanged).
*Trap:* scoring energy on whether it teaches behaviour by itself, or
treating it as an intrinsic reward.
**No ReLU behind energy** (user 2026-12-18). Energy's setpoint and wake
gradients reach the weights through the activation; a dead ReLU passes
none, so a forced neuron never learns to fire (zero-init ReLU RNN stayed
fully dead with energy on; leaky ReLU, softplus and tanh revived).
Use SiLU, GELU, tanh, leaky ReLU or softplus.
*Trap:* building workarounds (pre-activation sites, straight-through
gradients) to support ReLU; later activations already fix it.
**Its setpoint error is a required part** (user 2026-12-01): besides the
forward perturbation (forced fire / shut-off), each energy neuron gets a
backprop error toward keeping its energy at the setpoint (1.0), raising a
too-quiet neuron's activation and lowering a too-busy one's
(`energy.NeuronEnergy` energy_loss; `ScanEnergy.reactivity`, trainer
`--energy-reactivity`). The fast scan version used in track A had dropped it.
*Trap:* a perturbation-only energy.
Its strength scales as reactivity x tokens per call (the error is a sum
over tokens, the task loss a mean): in the duplicates sim the best codes
sat at r x T ~ 0.02-0.03 and the code collapsed above ~0.3 at every token
count ([results](results/2026-12-08-setpoint-vs-kl.md)). `energy.check_reactivity`
warns above 0.1 and raises above 1.0 (trainer `--energy-reactivity-limit`).
*Trap:* keeping a reactivity while changing the window length.
**The setpoint and the KL priors solve different problems, and both are
required** (user 2026-12-08). The setpoint error, with forced fire and
shut-off, extinguishes pathological attractors and boosts neurons that never
fire. The KL priors (population and per-unit) stop neurons from sharing one
activation or meaning, i.e. duplicates. Both are general problems, so neither
replaces the other. *Trap:* judging one by the other's job, or running
either alone and calling it "energy".
**The wake gradient is on by default** (`energy.WAKE_GRADIENT` = 1e-2,
trainer `--energy-wake`). A forced-fired neuron outputs a constant, so
without it firing teaches the neuron nothing. In the sim it steadied
training at a 30x learning rate and was neutral at the normal one
([capacity, section 4](results/2026-12-08-capacity.md)). The full guide to the
energy parts, defaults and trade-offs is the module docstring of
`sili_quartz/energy/energy.py`.

**Curiosity is predictive information, not prediction error** (working bet).
The drive is a pointwise mutual-information estimate between the past
(state, action) and the next state, through small projections, a bank of
recent pairs, and added unit noise, so the estimate is the MI of a noisy
channel and capped per dimension (a static code can't drive it to infinity).
*Trap:* "curiosity = surprise / prediction loss" (ICM/RND style), which
rewards noise sources and was not chosen.

**No crude output losses** (validated by failure). An entropy penalty on
the action output trained the output to be random and was removed. The
right entropy depends on the moment. Preferred: columns tied to the real
input and real output, energy for the neuron band, averaging so a few
forced neurons don't change behaviour. Every loss or guard is explained
first: what is measured, what is added, what the gradient does.
*Trap:* adding an entropy bonus, KL-to-uniform, or any loss computed
directly from an output statistic.

**Guards are two-sided thermostats** (validated by failure). A one-sided
dual overshot (entropy 0.05 → 1.4 and stuck). Every dose controller or
health dual gets a floor and a ceiling.
*Trap:* "push up when below the floor" only.

**KL to a frozen copy of the original policy is an oracle, not an arm.**
It is the behaviour-cloning target itself.
*Trap:* adding it as the "stability term" every RL fine-tuning paper uses.

## Representation: columns

**Depth columns, averaged, are the readout and the injection operator**
(working bet; chunk tether in use). The state is grouped into columns and
each column's *average* is what's read out or tied to a value. Averaging
(not summing, not picking a subset) keeps the readout in a single neuron's
range at the cost of ~1 bit, and every neuron in the column gets gradient.
In GameScaling, the chunk tether cuts the layers into chunks of 4; per
dimension, the average of a chunk's layer outputs after acting must match
that chunk's input on the next frame. The first chunks are tethered and the
ones nearest the output are left to the policy; the output tether ties the
last chunk to the emitted tokens.
*Trap:* saying "layer N's hidden state predicts the next frame", or
probing one layer's full vector with a fitted linear readout. If a single
layer in full carried the next frame it would both fail as a transformer
and ignore the previous layers. Grade the columns directly
(`tools/probes/world_model_probe.py --events`).

**Next-input prediction is graded on hard transitions** (planned metric).
Sparse short events, oversampling the biggest frame changes, scored against
the copy baseline ("gain"). Good curiosity should raise gain most there.
*Trap:* averaging over consecutive frames, where nearly every pair is
near-identical and copy wins.

**Keep wide states wide.** Emergent structure ("clocks") was seen in
recurrent states of 1000+. Shrinking to toy widths for convenience tests
the wrong thing.

## The sili substrate (optimizer, precision, sparsity)

**Importance is the optimizer** (validated as design constraint). One
optimizer state per synapse, so weight + importance fit ~1 byte/synapse at
fp4. Adam's two moments would break the memory budget. Low-bit instability
is first suspected in importance's own precision.
*Trap:* "add momentum/Adam to fix it". (Adam is allowed only in torch
reference code, e.g. the quartz Titans baselines.)

**Scale rank beats bit depth** (validated). Rank-N scales at fp4 beat
plain fp8 on recurrent / out-of-context tasks.
*Trap:* reaching for more bits.

**Noise keeps winning selection** (validated several times). Noise-scored
selection (sparse credit, sine-gate selection) beat signal-guided top-k
(|G|), which concentrates and stalls.
*Trap:* "pick the top-k by gradient magnitude".

**Sparsity thins weight, never severs reachability.** Every item must stay
able to reach and be trained back on by every other.
*Trap:* hard top-k / local windows that permanently starve distant items.

**Attention in sili is non-causal by default**; causal is opt-in and needs
KV caching. Long-term direction: sparse attention + recurrence instead of
causal attention + KV cache.

**Knobs come from proofs where possible.** Prefer a derived rule (Bend
proofs) over a tuned constant; when a knob remains, report the whole sweep
and the worst case. No LR schedules as fixes. Seeds = the same program run
N times; a flip between n=3 runs means more seeds, not RNG pinning; large
long-horizon differences are effects, not luck.

## Memory, recurrence and credit

**Memory as weights is the mid-term tier** (working bet). Titans-style
key→value memory (stores functions, capacity measurable), with a small
passed-state register (RMT alone can't bind keys to values). Previous-token
keys and episode-long backprop were required for beyond-window recall.

**Credit without BPTT** (validated in quartz): e-BPTT with the exact
Jacobian carry of the memory write; pure "spoofed" traces fail. e-prop
family, not literal multi-step BPTT.

**Intention carriers in GameScaling** (being tested, queue 26): short
trained thoughts (4 tokens) carried in context, training through the
recurrent (Gated DeltaNet) state via snapshots and a frozen cache, and a
longer KV window. Next: neuralese (continuous) thought tokens, a slow
decision model, an interoceptive cortex (the actor sees its own energy
state as an input).
*Trap:* treating the model as stateless per step, or using the long
post-hoc rationales GameScaling shipped with (too slow for real time).

## Method

**Evolutionary phylogenetic tree of runs.** Children branch from good
nodes; selection is multi-metric (healthy share, coherence, SVD of
standardized metrics for outliers), not one scalar.

**Online, embodied, continual.** The actor plays live (2060) while the
trainer updates it (P40) and syncs weight deltas back; nothing is offline
RL on a fixed dataset. The original GameScaling-0.8B stays untouched as the
reference.

**Present raw results before verdicts**; enumerate every difference
between arms before an A/B; measure what the model is doing before
inferring what to fix.

## Embodiment and infrastructure

**The AI drives a real desktop through robonet**, like a remote user:
screen frames in; keys, relative mouse moves and clicks out (6 steps of
33 ms per action, grammar-restricted decoding). It must handle menus and
the death screen itself. robonet is critical infrastructure: it must not
hang (lock around X calls, loop-stall exit and restart).

**Zero / random init is post-MVP.** Energy is one of the few ways to
recover from true zero init (variable dose); full zero-init would need
energy on every output token (online it gives "twitching").
