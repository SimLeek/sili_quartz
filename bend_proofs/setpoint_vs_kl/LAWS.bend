import Base

# LAWS: where energy's setpoint error and its KL priors pull a duplicate pair (two units carrying
# one feature) in opposite directions. Sign results only; the viable bounds are measured in
# docs/results/2026-12-08-setpoint-vs-kl.md.
#
# Pair model: a feature of activity A is split x + y = A between two units (x = y = A/2: a
# duplicate; x = A, y = 0: separated, the second unit freed). The decoder makes up the split,
# so reconstruction is flat along it and the priors decide.
#
# Setpoint (laws 1-8). With the scan dose (drive = cost * layer mean), each unit's energy settles
# at a linear function of its activity, e_i = g (M - x_i), and the setpoint error is
# sum_i (e_i - s)^2. In whole numbers: Sp(x, y, m) = (x - m)^2 + (y - m)^2, m standing for the
# target activity M - s / g. The algebra: Sp(x, y, m) - Sp(A/2, A/2, m) = (x - y)^2 / 2, so
#   - the setpoint is convex in the split with its minimum at the duplicate (x = y): it pulls
#     toward equal shares, i.e. toward duplicates;
#   - the target m (so the setpoint s) cancels: it sets the layer's overall activity, not the split.
# Fire and shut-off clip energy to [-2, 2], so the energy gap between the two units is at most 4;
# laws 7-8 are the clipped case (the gap capped at 4 energy units), where the cost of separating
# is at most 8 per token, again for every s.
#
# Per-unit KL with a spare unit (laws 9-11), d = 1/4, exp(m KL) fractions as in kl_duplicates.
# In an overcomplete layer (more units than features) a freed unit has nothing new to carry and
# falls silent (rate 0). Duplicates (q, q) against separated (q, 0):
#   - q = 1/2: duplicates 16/9 < separated 64/27: the per-unit KL prefers the duplicate;
#   - q = 3/4: duplicates 81 > separated 256/9: it prefers separating;
#   - q = 2/3: K(2/3) > K(0), so the crossover q* lies in (1/2, 2/3) = (2d, 8d/3).
# So per-unit KL, like the setpoint, keeps spare units busy: it only removes duplicates of
# features firing above q*. (Population KL removes a copy wherever the token's active share
# exceeds d: kl_duplicates, case 1.)

# exp(m KL(a/m || 1/4)) = Kl.num(a, m) / Kl.den(a, m), as in kl_duplicates/LAWS.bend (copied:
# importing that file would import its laws too)
def Kl.pow(+b: Nat, e: Nat) -> Nat:
  match e:
    case 0n:
      1n
    case 1n+p:
      Nat.mul(b, Kl.pow(b, p))

def Kl.num(+a: Nat, +m: Nat) -> Nat:
  Nat.mul(Kl.pow(Nat.mul(4n, a), a), Kl.pow(Nat.mul(4n, Nat.sub(m, a)), Nat.sub(m, a)))

def Kl.den(+a: Nat, +m: Nat) -> Nat:
  Nat.mul(Kl.pow(m, a), Kl.pow(Nat.mul(3n, m), Nat.sub(m, a)))

def Sv.dist(+a: Nat, +b: Nat) -> Nat:
  Nat.add(Nat.sub(a, b), Nat.sub(b, a))

def Sv.sq(+a: Nat) -> Nat:
  Nat.mul(a, a)

def Sv.sp(+x: Nat, +y: Nat, +m: Nat) -> Nat:
  Nat.add(Sv.sq(Sv.dist(x, m)), Sv.sq(Sv.dist(y, m)))

# --- setpoint, A = 8: separated (8, 0) costs (8 - 0)^2 / 2 = 32 more than the duplicate (4, 4) ---

# LAW 1. at target m = 0
law sp_sep_m0:
  {Sv.sp(8n, 0n, 0n) == Nat.add(Sv.sp(4n, 4n, 0n), 32n) : Nat}

# LAW 2. at m = 2
law sp_sep_m2:
  {Sv.sp(8n, 0n, 2n) == Nat.add(Sv.sp(4n, 4n, 2n), 32n) : Nat}

# LAW 3. at m = 4
law sp_sep_m4:
  {Sv.sp(8n, 0n, 4n) == Nat.add(Sv.sp(4n, 4n, 4n), 32n) : Nat}

# LAW 4. at m = 6: the gap is 32 for every target (the setpoint cancels)
law sp_sep_m6:
  {Sv.sp(8n, 0n, 6n) == Nat.add(Sv.sp(4n, 4n, 6n), 32n) : Nat}

# LAW 5. a partial split (6, 2) costs (6 - 2)^2 / 2 = 8 more: convex, minimum at the duplicate
law sp_partial_m0:
  {Sv.sp(6n, 2n, 0n) == Nat.add(Sv.sp(4n, 4n, 0n), 8n) : Nat}

# LAW 6. the same at m = 6
law sp_partial_m6:
  {Sv.sp(6n, 2n, 6n) == Nat.add(Sv.sp(4n, 4n, 6n), 8n) : Nat}

# --- clipped: energies in [-2, 2] shifted to [0, 4]; the setpoint s in {0, 1} sits at 2 + s ---

# LAW 7. s = 0: separated energies (4, 0) cost 8 more than the duplicate (2, 2)
law sp_clip_s0:
  {Sv.sp(4n, 0n, 2n) == Nat.add(Sv.sp(2n, 2n, 2n), 8n) : Nat}

# LAW 8. s = 1: still 8 (the cap does not depend on s)
law sp_clip_s1:
  {Sv.sp(4n, 0n, 3n) == Nat.add(Sv.sp(2n, 2n, 3n), 8n) : Nat}

# --- per-unit KL with a silent spare, d = 1/4 ---

# LAW 9. q = 1/2 (m = 2, values from kl_duplicates laws 1 and 3): duplicates (4/3)(4/3) = 16/9
# against separated (4/3)(16/9) = 64/27; cross-multiplied 64 * 9 - 16 * 27 = 144 > 0: the
# separated code pays more, so the per-unit KL keeps the duplicate.
law unit_q_half_prefers_dup:
  {Nat.sub(Nat.mul(64n, 9n), Nat.mul(16n, 27n)) == 144n : Nat}

# LAW 10. q = 3/4 (m = 4; law 4 there: 9, and exp(4 KL(0)) = (16/9)^2 = 256/81): duplicates
# 9 * 9 = 81 against separated 9 * 256/81 = 256/9; 81 * 81 - 9 * 256 = 4257 > 0: separating wins.
law unit_q_three_quarters_prefers_sep:
  {Nat.sub(Nat.mul(81n, 81n), Nat.mul(9n, 256n)) == 4257n : Nat}

# LAW 11. exp(3 KL(2/3 || 1/4)) = 256/81: numerator 8^2 * 4 = 256 ...
law kl_two_thirds_three:
  {Kl.num(2n, 3n) == 256n : Nat}

# LAW 12. ... over 3^2 * 9 = 81.
law kl_two_thirds_three_den:
  {Kl.den(2n, 3n) == 81n : Nat}

# LAW 13. exp(3 KL(0 || 1/4)) = 1728/729 = (27 * 64)/(27 * 27) = 64/27: numerator ...
law kl_zero_three:
  {Kl.num(0n, 3n) == Nat.mul(27n, 64n) : Nat}

# LAW 14. ... and denominator.
law kl_zero_three_den:
  {Kl.den(0n, 3n) == Nat.mul(27n, 27n) : Nat}

# LAW 15. K(2/3) > K(0): 256 * 27 - 64 * 81 = 1728 > 0. With law 9, the crossover q* where
# separating starts to pay lies in (1/2, 2/3).
law kl_crossover_bracket:
  {Nat.sub(Nat.mul(256n, 27n), Nat.mul(64n, 81n)) == 1728n : Nat}
