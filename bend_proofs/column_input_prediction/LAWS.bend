import Base

# LAWS: can an image encoder train itself by column-average next-input prediction (user, 2026-12-20)?
# Each predicted value of the next frame (a pixel or a pooled block, at the column's own x, y) is the
# average of a group of g neurons (a column across layers and / or channels). Values are whole numbers
# (pixel intensities); a group of g predicts the value t when its sum is g t, and its error is the
# squared distance (sum - g t)^2. What the laws settle:
#
# A. Target (laws 1-2). Graded against its own next embedding, a constant encoder has zero error on every
#    sequence: a trivial minimiser (collapse). Graded against the raw next input, a constant output pays
#    for every change in the frames: no trivial minimiser while the input changes.
# B. Neurons per value (laws 3-5). One neuron per value on a still screen has a single zero-error output,
#    the input itself: a copy neuron. A group of 2 has 2t + 1 zero-error splits (law 4), and moving
#    activity between its neurons leaves the prediction unchanged for every state (law 5): g - 1 free
#    directions per value, which the rest of the model can use.
# C. Mixing gradients (laws 5-8). A downstream gradient's split part (sum-free) costs prediction nothing
#    (law 5). Its sum part, against alpha x the column loss, settles at an offset beta G / (2 alpha) (hand
#    algebra, checked with fractions: laws 6-7), so the prediction cost grows as beta^2 (law 8).
# D. Copy (laws 9-10). On a mostly still frame copy is optimal on every still cell, so a uniformly
#    weighted loss spends most of its weight where nothing is learned; weighting by change moves it to
#    the cells that changed.
# E. Stages (law 11). A pooled (downscaled) target is the sum of the pixel targets in either order, so a
#    stage predicting the pooled image and the stage below predicting pixels agree when the lower is
#    exact: stages do not fight.

def Cp.dist(+a: Nat, +b: Nat) -> Nat:
  Nat.add(Nat.sub(a, b), Nat.sub(b, a))

def Cp.sq(+a: Nat) -> Nat:
  Nat.mul(a, a)

# squared error of a 2-neuron column (a, b) predicting value t
def Cp.col2(+a: Nat, +b: Nat, +t: Nat) -> Nat:
  Cp.sq(Cp.dist(Nat.add(a, b), Nat.mul(2n, t)))

def Cp.is_zero(x: Nat) -> Nat:
  match x:
    case 0n:
      1n
    case 1n+p:
      0n

# number of splits (a, s - a), a = 0..n, of a 2-neuron column with zero error for value t
def Cp.zeros2(n: Nat, +s: Nat, +t: Nat) -> Nat:
  match n:
    case 0n:
      Cp.is_zero(Cp.col2(0n, s, t))
    case 1n++p:
      Nat.add(Cp.is_zero(Cp.col2(1n+p, Nat.sub(s, 1n+p), t)), Cp.zeros2(p, s, t))

# --- A. target: the raw next input, not the encoder's own next output -----------------------------------

# LAW 1 (cannot). Graded against its own next output, a constant encoder c has zero error, for every c.
law own_target_collapses:
  for +c: Nat
  {Cp.dist(c, c) == 0n : Nat}

# LAW 2 (can). Graded against raw frames 3 then 7, a constant output c misses by 4 in total or more, for
# every c (written 4 - error == 0, truncated subtraction): the change in the input is always paid.
law raw_target_pays_change:
  for +c: Nat
  {Nat.sub(4n, Nat.add(Cp.dist(c, 3n), Cp.dist(c, 7n))) == 0n : Nat}

# --- B. neurons per predicted value -----------------------------------------------------------------------

# LAW 3. One neuron for value 5 on a still screen (next = current = 5): zero error at 5, error 1 at 4 and 6:
# its only optimum is its input, a copy neuron.
law single_neuron_pinned:
  {Nat.add(Cp.sq(Cp.dist(5n, 5n)), Nat.add(Cp.sq(Cp.dist(4n, 5n)), Cp.sq(Cp.dist(6n, 5n)))) == 2n : Nat}

# LAW 4. Two neurons for value 3: all 7 splits (0, 6) ... (6, 0) have zero error (2t + 1 optima, one free
# direction).
law pair_has_free_direction:
  {Cp.zeros2(6n, 6n, 3n) == 7n : Nat}

# LAW 5. Moving k from one neuron of a pair to the other leaves the pair's error unchanged, for every
# state and target: the free direction costs prediction nothing, so the downstream gradient's split part
# trains freely.
law split_move_free:
  for +a: Nat
  for +b: Nat
  for +k: Nat
  for +t: Nat
  {Cp.sq(Cp.dist(Nat.add(Nat.add(a, k), b), Nat.mul(2n, t))) == Cp.sq(Cp.dist(Nat.add(a, Nat.add(k, b)), Nat.mul(2n, t))) : Nat}

# --- C. alpha x column loss + beta x downstream, along the sum direction -----------------------------------
# Loss alpha (s - T)^2 - beta G s (G the downstream gradient's sum part) is least at s - T = beta G / (2 alpha);
# the column then misses by that offset, costing alpha offset^2 = beta^2 G^2 / (4 alpha).

# LAW 6. alpha = 1, beta = 1/10, G = 10: offset beta G / (2 alpha) = 1/2 (cross-multiplied: 2 * 1 * 10 =
# 1 * (2 * 1 * 10)).
law offset_small_beta:
  {Nat.mul(2n, Nat.mul(1n, 10n)) == Nat.mul(1n, Nat.mul(2n, Nat.mul(1n, 10n))) : Nat}

# LAW 7. alpha = beta = 1, G = 10: offset 5 (5 * 2 = 10).
law offset_equal_weights:
  {Nat.mul(5n, 2n) == 10n : Nat}

# LAW 8. Prediction cost alpha offset^2: 1/4 at beta = 1/10 against 25 at beta = 1: 10 times less beta
# costs 10^2 = 100 times less (25 * 4 = 100 * 1). beta near 0 leaves the column's prediction nearly intact.
law cost_quadratic_in_beta:
  {Nat.mul(25n, 4n) == Nat.mul(100n, 1n) : Nat}

# --- D. copy on a mostly still frame -------------------------------------------------------------------------
# Four cells, three still, one changes 2 -> 6. Copy's error: 0, 0, 0, 16.

# LAW 9. Uniform weights: the still cells, where copy is already exact and nothing is learned, hold 3 of
# the 4 weights.
law uniform_weight_on_still:
  {Nat.add(Cp.dist(2n, 6n), Nat.mul(3n, Cp.dist(5n, 5n))) == 4n : Nat}

# LAW 10. Weight = change + floor 1: still cells 1 each, the changed cell 1 + 4 = 5, so it holds 5 of 8.
law change_weight_on_change:
  {Nat.add(Nat.add(1n, Cp.dist(2n, 6n)), Nat.mul(3n, Nat.add(1n, Cp.dist(5n, 5n)))) == 8n : Nat}

# --- E. stages ----------------------------------------------------------------------------------------------

# LAW 11. A 2 x 2 block (a b / c d) pooled by rows or by columns gives the same target: a lower stage exact
# on pixels makes the stage above exact on the pooled image.
law pooled_target_consistent:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  for +d: Nat
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}

# --- F. what the weight may read (added 2026-12-21) ----------------------------------------------------------
# One input, copy 0, and two equally likely next values: 0 (still) and 4 (changed). A weighted squared loss
# sum w (p - y)^2 is least at p = sum w y / sum w (written cross-multiplied). The unweighted optimum is the
# mean, 2. Laws 9-10's floor 1 was an illustration, not derived: a weight that reads the target (change
# |y - copy| + floor) moves the optimum off the mean at every floor; a weight read from the input alone
# (the same for both outcomes) never does.

# LAW 12. Target-read weight, floor 1 (weights 1 and 5): optimum 10/3, not 2 (3 * 20 = 10 * 6).
law target_weight_floor1_biased:
  {Nat.mul(3n, Nat.add(Nat.mul(0n, 1n), Nat.mul(4n, 5n))) == Nat.mul(10n, Nat.add(1n, 5n)) : Nat}

# LAW 13. Floor 0.1 (weights x 10: 1 and 41): optimum 82/21, nearly always-changed (21 * 164 = 82 * 42).
law target_weight_floor_tenth_biased:
  {Nat.mul(21n, Nat.add(Nat.mul(0n, 1n), Nat.mul(4n, 41n))) == Nat.mul(82n, Nat.add(1n, 41n)) : Nat}

# LAW 14. Floor 10 (weights 10 and 14): optimum 7/3, still off 2 (3 * 56 = 7 * 24): a higher floor
# shrinks the bias (here 4 / (2 + floor)) but never removes it.
law target_weight_floor10_biased:
  {Nat.mul(3n, Nat.add(Nat.mul(0n, 10n), Nat.mul(4n, 14n))) == Nat.mul(7n, Nat.add(10n, 14n)) : Nat}

# LAW 15. Input-read weight w, the same for both outcomes: optimum 2, the mean, for every w
# (2 * (w + w) = 0 w + 4 w).
law input_weight_unbiased:
  for +w: Nat
  {Nat.mul(2n, Nat.add(w, w)) == Nat.add(Nat.mul(0n, w), Nat.mul(4n, w)) : Nat}
