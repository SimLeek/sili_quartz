# Energy controller (TODO 2d)

A research write-up in paper order. Each part is written when its stage is done.

1. [Introduction and related work](1-introduction.md): what our energy is, who
   has built something like it, and who has built a controller for it. First
   and second pass, 2026-11-23: the systems that work between boredom and
   confusion, compared in detail, and the candidates they imply. Written
   before any methodology was chosen.
2. [Methodology](2-methodology.md): draft, 2026-11-23. Rules, shared parts,
   track P (loop test, collapse loop) and track A (reward-free Minecraft via
   robonet), in order, with readings fixed before results.
   - [Track A objectives: what the math says](track-a-objective-math.md),
     2026-11-27: why the MI arms found static screens, why our A2 rewards
     randomness, why the input tether is a real bound, and the ladder of arms.
   - [Track A: evolution, methodology and results](track-a-required-pieces.md),
     from 2026-11-27: core requirements, the evolutionary method, the tree of
     runs (why each piece is required, kept off or rejected), the run plan and
     its options, and the pieces with their evidence. Raw results also go in
     `docs/results/`, as before; offline measurements of the checkpoints are in
     [checkpoint probes](../results/2026-11-27-checkpoint-probes.md).
   - [Input prediction](input-prediction.md), from 2026-12-01: methods tracker.
3. [Results](3-results.md), preliminary, 2026-12-06: the predictor and energy
   setpoint B line with its reverse ablations, and what they show so far.
4. Conclusion: not yet.

Background: the [collapse site sweep](../results/2026-11-23-collapse-site-sweep.md)
(a fixed dose holds test perplexity at about 78 over 10 self-trained generations)
and TODO.md 2d.
