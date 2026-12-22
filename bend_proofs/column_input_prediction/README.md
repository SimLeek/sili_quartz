# Column-average next-input prediction for the image encoder

Question (user, 2026-12-20, next RL PR part 1): a zero- or random-init net has to learn its own image
encoder. Can the encoder train itself by predicting the next frame with column averages (each predicted
value of the next frame, at the column's own x, y, is the average of a group of neurons), with the rest of
the model's gradient mixed in at a small weight? What can and cannot work?

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 15 check, < 1 s; false variants (law 2's bound 4
-> 5, law 4's 7 -> 8, law 8's 100 -> 99, law 1 against a fixed 0 instead of c) fail).** Whole numbers
throughout: a group of g neurons predicts the value t when its sum is g t; error = (sum - g t)^2.

| | law | what it says |
|---|---|---|
| A | 1 `own_target_collapses` | graded against its own next output, a constant encoder has zero error, for every constant: collapse |
| A | 2 `raw_target_pays_change` | graded against raw frames 3 then 7, every constant output misses by 4 or more: no trivial minimiser |
| B | 3 `single_neuron_pinned` | one neuron per value on a still screen: zero error only at its input (a copy neuron) |
| B | 4 `pair_has_free_direction` | two neurons for value 3: all 7 splits (0, 6) ... (6, 0) are exact |
| B, C | 5 `split_move_free` | moving k between a pair's neurons leaves its error unchanged, for every state and target |
| C | 6, 7 | alpha (s - T)^2 - beta G s settles at offset beta G / (2 alpha): 1/2 at beta = 1/10, 5 at beta = 1 (alpha = 1, G = 10) |
| C | 8 `cost_quadratic_in_beta` | prediction cost alpha offset^2: 10x less beta costs 100x less |
| D | 9, 10 | 3 still cells + 1 that changes 2 -> 6: uniform weights put 3/4 on the still cells (copy is exact there, nothing learned); weight = change + 1 puts 5/8 on the changed cell |
| E | 11 `pooled_target_consistent` | a 2 x 2 block pooled by rows or by columns gives the same target |
| F | 12-14 `target_weight_*_biased` | next value 0 or 4 (copy 0), weight = change + floor: optimum 10/3 at floor 1, 82/21 at floor 0.1, 7/3 at floor 10, never the mean 2 (added 2026-12-21; a false "= 2" fails) |
| F | 15 `input_weight_unbiased` | a weight read from the input alone (the same for both outcomes): optimum 2, the mean, for every weight |

The offset algebra of laws 6-8 is derived by hand (minimise a quadratic) and the laws check the resulting
fractions, as in `../learning_progress`.

**What follows.**

1. **The target must be the raw next input** (or a fixed transform of it: pooled, downscaled), never the
   encoder's own next output: that has the trivial minimiser (law 1). With the raw input it has none while
   the input changes (law 2). This is why the earlier worry ("the predictor could make frames predictable by
   making them all look alike") does not apply to this design.
2. **Several neurons per predicted value, never one** (laws 3-5). One neuron per value is pinned to its
   input on still frames, a copy neuron that wastes memory and compute. A group of g leaves g - 1 free
   directions per value (2t + 1 exact splits for g = 2), and moves along them cost prediction nothing.
   Columns across layers and channel groups (R/G/B on channels [0, 10), [10, 20), [20, 30) of a 30-channel
   layer) are this same grouping.
3. **Mixing gradients works with alpha near 1, beta near 0** (laws 5-8): the downstream gradient's part
   along the free directions trains the encoder for the actor and the rest of the model at no prediction
   cost; its part along the column sums is held by alpha, leaving an offset beta G / (2 alpha) whose cost
   falls as beta^2. One backprop with the downstream gradient scaled by beta at the encoder's output, or two
   models whose gradients are pre-mixed, give the same mix.
4. **Weight the loss by change** (laws 9-10), as `PerTokenTether`'s weight "change" does: otherwise most of
   the loss sits on still cells where copy is exact and nothing is learned. **But read the change from the
   input, not the target** (laws 12-15, 2026-12-21): a weight computed from the next frame (copy's error
   against it) moves the optimum off the expected next frame toward "it changed", at every floor (the
   floor only shrinks the bias, here 4 / (2 + floor)); laws 9-10's floor 1 was an illustration, not an
   optimum. A weight from the input alone (the change between the window's last two frames) keeps the
   optimum at the mean for any weights and still puts the loss where things move.
5. **Stages agree** (law 11): a multi-stage encoder can predict one downscaled image per stage (each stage's
   pooled target), and an exact lower stage makes the upper exact; they never pull against each other.

**What this does not settle (measure on video, part 1).** Whether the first layers grow edge-orientation
detectors and the deep columns "object" neurons; which compression ratio works (a 16 x 16 x 3 patch into
768 values is no compression, so predict the patch; into 128, a downscaled patch); the real gradient
dynamics (laws 6-8 are one quadratic, not a network); and whether the free directions are what the
downstream gradient actually uses.
