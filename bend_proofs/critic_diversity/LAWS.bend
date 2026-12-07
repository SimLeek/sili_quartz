import Base

# LAWS: telling "the agent visits more abstract variety" (H1) apart from "the network spreads the
# same content over more neurons" (H2), for TODO_intrinsic_rl.md's critic/diversity question.
#
# Diversity of a set of frames at a layer = the participation ratio of their Gram matrix G
# (G[i][j] = layer output of frame i . layer output of frame j):  PR = tr(G)^2 / tr(G^2),
# the order-2 effective number of directions (tools/probes/layer_diversity_probe.py reports it
# with the order-1 eigen-entropy). Two frames, so G = [[a, b], [b, c]]:
#   tr(G) = a + c,   tr(G^2) = a^2 + 2 b^2 + c^2.
# PRs are compared by cross-multiplying (whole numbers only):
#   PR(G) >= PR(H)  <=>  tr(G)^2 * tr(H^2) >= tr(H)^2 * tr(G^2).
#
# H2 (laws 1-3): duplicating every neuron (the same content on twice the units) doubles every
# Gram entry, so tr doubles and tr(G^2) quadruples: PR is unchanged. Redundancy cannot raise this
# diversity.
# H1 (laws 4-7): with ONE fixed encoder, frames can be farther apart in pixels and closer in the
# encoder's features, or the other way round. Pixel diversity and layer diversity can move in
# opposite directions with nothing about the encoder changing.
# Any depth (user): a layer's input is the previous layer's output, i.e. "pixels" with a different
# number of channels. So "pixels" above can be the input to any layer and "encoder" any one layer,
# and by induction over layers both results hold at every depth. Laws 1-3: duplicating the units at
# any layer leaves that layer's PR unchanged. Laws 4-7: each layer can reverse the diversity order
# of its input, and so can any stack of layers (a stack is itself one fixed encoder).

def Div.dot3(x1: Nat, x2: Nat, x3: Nat, y1: Nat, y2: Nat, y3: Nat) -> Nat:
  Nat.add(Nat.mul(x1, y1), Nat.add(Nat.mul(x2, y2), Nat.mul(x3, y3)))

# the same two frames with every neuron duplicated: (x1, x2, x3, x1, x2, x3)
def Div.dot3_dup(+x1: Nat, +x2: Nat, +x3: Nat, +y1: Nat, +y2: Nat, +y3: Nat) -> Nat:
  Nat.add(Div.dot3(x1, x2, x3, y1, y2, y3), Div.dot3(x1, x2, x3, y1, y2, y3))

def Div.tr(a: Nat, c: Nat) -> Nat:
  Nat.add(a, c)

def Div.trsq(+a: Nat, +b: Nat, +c: Nat) -> Nat:
  Nat.add(Nat.mul(a, a), Nat.add(Nat.mul(2n, Nat.mul(b, b)), Nat.mul(c, c)))

# one side of the cross-multiplied comparison: tr(G)^2 * tr(H^2)
def Div.cross(+ga: Nat, +gc: Nat, +ha: Nat, +hb: Nat, +hc: Nat) -> Nat:
  Nat.mul(Nat.mul(Div.tr(ga, gc), Div.tr(ga, gc)), Div.trsq(ha, hb, hc))

# --- H2: redundancy. Frames u = (1, 0, 0), v = (1, 1, 0). ---
# G = [[1, 1], [1, 2]] (PR 9/7); duplicated neurons: G' = [[2, 2], [2, 4]].

# LAW 1. Duplicated neurons double the Gram entry u.v (1 -> 2).
law dup_doubles_entry:
  {Div.dot3_dup(1n, 0n, 0n, 1n, 1n, 0n) == Nat.mul(2n, Div.dot3(1n, 0n, 0n, 1n, 1n, 0n)) : Nat}

# LAW 2. ... and v.v (2 -> 4).
law dup_doubles_diagonal:
  {Div.dot3_dup(1n, 1n, 0n, 1n, 1n, 0n) == 4n : Nat}

# LAW 3. PR(G') = PR(G): tr(G')^2 tr(G^2) = tr(G)^2 tr(G'^2) (36 * 7 = 9 * 28 = 252).
law dup_keeps_pr:
  {Div.cross(2n, 4n, 1n, 1n, 2n) == Div.cross(1n, 2n, 2n, 2n, 4n) : Nat}

# --- H1: the data, one fixed encoder. Pixels (p1, p2, p3); the encoder's two features are
# (p1 + p2, p3): it sees "something on the left or the right" as one thing.
# Set A (new terrain): (1, 0, 0), (0, 1, 0): apart in pixels, the same feature (1, 0) twice.
# Set B (an abstract change): (1, 0, 0), (1, 0, 1): features (1, 0), (1, 1).
# Pixel Grams: A = [[1, 0], [0, 1]] (PR 2), B = [[1, 1], [1, 2]] (PR 9/7).
# Feature Grams: A = [[1, 1], [1, 1]] (PR 1), B = [[1, 1], [1, 2]] (PR 9/7).

# LAW 4. Pixels: tr(A)^2 tr(B^2) = 4 * 7 = 28 ...
law pixels_A_side:
  {Div.cross(1n, 1n, 1n, 1n, 2n) == 28n : Nat}

# LAW 5. ... > tr(B)^2 tr(A^2) = 9 * 2 = 18: A is more diverse in pixels.
law pixels_B_side:
  {Div.cross(1n, 2n, 1n, 0n, 1n) == 18n : Nat}

# LAW 6. Features: tr(A)^2 tr(B^2) = 4 * 7 = 28 ...
law features_A_side:
  {Div.cross(1n, 1n, 1n, 1n, 2n) == 28n : Nat}

# LAW 7. ... < tr(B)^2 tr(A^2) = 9 * 4 = 36: B is more diverse in the encoder's features.
law features_B_side:
  {Div.cross(1n, 2n, 1n, 1n, 1n) == 36n : Nat}
