import Base

# LAWS: does energy's KL sparsity prior penalize duplicate neurons (two units carrying one
# feature)? Population KL (ours: the active share of the units on each token against the target
# density d) against per-unit rate KL (each unit's firing rate over inputs against d).
#
# KL(r || d) = r log(r/d) + (1 - r) log((1 - r)/(1 - d)). For r = a/m and d = 1/4, exp(m KL) is
# the whole-number fraction
#   num(a, m) = (4a)^a (4(m - a))^(m - a),   den(a, m) = m^a (3m)^(m - a)
# so KL sums are compared through products of these fractions (no logs). A sum of KLs becomes a
# product of exp-fractions; a larger product = a larger penalty.
#
# Code P has a duplicate pair, code Q has two distinct units; d = 1/4 (sparse).
# Case 1, two inputs (feature A on input 1, feature B on input 2), two units:
#   P: both units fire on input 1      rates (1/2, 1/2); active share per token (1, 0)
#   Q: unit 1 on input 1, unit 2 on 2  rates (1/2, 1/2); active share per token (1/2, 1/2)
#   per-unit KL: equal (laws 6, 7: blind, the rates are the same);
#   population KL: P 256/9 > Q 16/9 (laws 8, 9): duplicates make the per-token count swing.
# Case 2, four inputs (A on inputs 1-3, B on input 4), two units:
#   P: both units on A                 rates (3/4, 3/4)
#   Q: unit 1 on A, unit 2 on B        rates (3/4, 1/4)
#   per-unit KL: P 81 > Q 9 (laws 10, 11): two copies of a frequent feature both sit above d.
# Case 3 (no computation needed): a duplicate pair and two distinct features that always
# co-occur have the same firing pattern, so every rate-based prior (either kind) gives them the
# same penalty. Only the content (the task gradient) separates them; the prior sets the budget.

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

# --- exp(m KL) values, reduced (cross-multiplied: num * q == den * p for the value p/q) ---

# LAW 1. exp(2 KL(1/2 || 1/4)) = 4/3.
law kl_half_two:
  {Nat.mul(Kl.num(1n, 2n), 3n) == Nat.mul(Kl.den(1n, 2n), 4n) : Nat}

# LAW 2. exp(2 KL(1 || 1/4)) = 16.
law kl_one_two:
  {Kl.num(2n, 2n) == Nat.mul(Kl.den(2n, 2n), 16n) : Nat}

# LAW 3. exp(2 KL(0 || 1/4)) = 16/9.
law kl_zero_two:
  {Nat.mul(Kl.num(0n, 2n), 9n) == Nat.mul(Kl.den(0n, 2n), 16n) : Nat}

# LAW 4. exp(4 KL(3/4 || 1/4)) = 9.
law kl_three_quarters:
  {Kl.num(3n, 4n) == Nat.mul(Kl.den(3n, 4n), 9n) : Nat}

# LAW 5. exp(4 KL(1/4 || 1/4)) = 1 (at the target, no penalty).
law kl_at_target:
  {Kl.num(1n, 4n) == Kl.den(1n, 4n) : Nat}

# --- Case 1: duplicates with balanced rates ---

# LAW 6. Per-unit, P: (4/3)(4/3) -> numerator 16 over 9.
law case1_unit_P:
  {Nat.mul(4n, 4n) == 16n : Nat}

# LAW 7. Per-unit, Q: also (4/3)(4/3): per-unit KL is blind to these duplicates (P = Q).
law case1_unit_Q_equal:
  {Nat.mul(Nat.mul(4n, 4n), 9n) == Nat.mul(Nat.mul(3n, 3n), 16n) : Nat}

# LAW 8. Population, P: tokens with share 1 and 0: 16 * 16/9 = 256/9 ...
law case1_pop_P:
  {Nat.mul(16n, 16n) == 256n : Nat}

# LAW 9. ... against Q: (4/3)(4/3) = 16/9. Cross-multiplied, 256 * 9 > 16 * 9: the population
# KL penalizes the duplicates (P - Q, in whole numbers, is 240 * 9 = 2160 > 0).
law case1_pop_gap:
  {Nat.sub(Nat.mul(256n, 9n), Nat.mul(16n, 9n)) == 2160n : Nat}

# --- Case 2: duplicates of a frequent feature ---

# LAW 10. Per-unit, P: rates (3/4, 3/4): 9 * 9 = 81 ...
law case2_unit_P:
  {Nat.mul(9n, 9n) == 81n : Nat}

# LAW 11. ... against Q: rates (3/4, 1/4): 9 * 1 = 9. The per-unit KL penalizes these
# duplicates (81 > 9).
law case2_unit_gap:
  {Nat.sub(81n, Nat.mul(9n, 1n)) == 72n : Nat}
