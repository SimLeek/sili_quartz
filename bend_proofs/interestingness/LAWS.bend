import Base

# LAWS: what "interesting" can be, in exact whole numbers, and which regime each objective prefers.
#
# Interesting (user, 2026-12-11): high surprise relative to a model, without collapsing into noise. For a
# process (a model's activity, its actions, or what it shows), two quantities per step:
#   h = H(next | previous): the entropy rate, new information per step (surprise);
#   E = I(previous ; next): structure, how much the past predicts the future (lag-1 excess entropy).
# Constant processes, loops and noise sit on the edges of the (h, E) plane (Crutchfield & Feldman), so
# "interesting" needs both: h > 0 and E > 0.
#
# Whole-number forms, for a cyclic sequence of N steps with pair counts n_xy and marginals n_x, n_y:
#   exp(N E) = N^N * prod n_xy^n_xy / (prod n_x^n_x * prod n_y^n_y)
#   exp(N h) = prod n_x^n_x / prod n_xy^n_xy
# E = 0 is "numerator == denominator"; E > 0 is "numerator == denominator + a positive gap"; likewise h.
# Common factors are divided out before comparing: the checker's naturals are unary, so values stay small.
#
# Processes (cyclic, binary):
#   constant   00       N = 2: pair 00 x2                            (a dark room)
#   noise      0011     N = 4: every pair once (00 01 11 10)          (white noise, idealized)
#   loop       01       N = 2: pairs 01 x1, 10 x1                     (a period-2 cycle: menu flashing)
#   chain      000111   N = 6: pairs 00 x2, 01 x1, 11 x2, 10 x1       (sticky: stays 2/3, switches 1/3)

def Pw.pow(+b: Nat, e: Nat) -> Nat:
  match e:
    case 0n:
      1n
    case 1n+p:
      Nat.mul(b, Pw.pow(b, p))

# n^n, the factor each count contributes
def Pw.self(+n: Nat) -> Nat:
  Pw.pow(n, n)

# --- constant: n_00 = 2; n_0 = 2 at both ends -------------------------------------------------------

# LAW 1. E = 0: 2^2 * 2^2 == 2^2 * 2^2
law constant_E_zero:
  {Nat.mul(Pw.self(2n), Pw.self(2n)) == Nat.mul(Pw.self(2n), Pw.self(2n)) : Nat}

# LAW 2. h = 0: 2^2 == 2^2
law constant_h_zero:
  {Pw.self(2n) == Pw.self(2n) : Nat}

# --- noise: every pair once; n_0 = n_1 = 2 at both ends ----------------------------------------------

# LAW 3. E = 0: 4^4 * 1^1^4 == (2^2)^4
law noise_E_zero:
  {Nat.mul(Pw.self(4n), Pw.pow(Pw.self(1n), 4n)) == Pw.pow(Pw.self(2n), 4n) : Nat}

# LAW 4. h = log 2, the most a binary process carries: exp(4 h) = 2^2 2^2 / 1 = 2^4
law noise_h_max:
  {Nat.mul(Pw.self(2n), Pw.self(2n)) == Pw.pow(2n, 4n) : Nat}

# --- loop: pairs 01, 10 once each; n_0 = n_1 = 1 at both ends ----------------------------------------

# LAW 5. E = log 2: exp(2 E) = 2^2 1 1 / (1 1 1 1) = 2^2
law loop_E_log2:
  {Nat.mul(Pw.self(2n), Nat.mul(Pw.self(1n), Pw.self(1n))) == Nat.mul(Pw.pow(2n, 2n), Pw.pow(Pw.self(1n), 4n)) : Nat}

# LAW 6. h = 0: 1^1 1^1 == 1^1 1^1. A loop says nothing new per step
law loop_h_zero:
  {Nat.mul(Pw.self(1n), Pw.self(1n)) == Nat.mul(Pw.self(1n), Pw.self(1n)) : Nat}

# --- chain: 00 x2, 01 x1, 11 x2, 10 x1; n_0 = n_1 = 3 at both ends ------------------------------------

# LAW 7. E > 0: exp(6 E) = 6^6 2^2 2^2 / (3^3)^4. With 6^6 = 2^6 3^6, dividing by 3^6:
# 2^6 * 2^2 * 2^2 = 3^6 + 295 (1024 = 729 + 295)
law chain_E_positive:
  {Nat.mul(Pw.pow(2n, 6n), Nat.mul(Pw.self(2n), Pw.self(2n))) == Nat.add(Pw.pow(3n, 6n), 295n) : Nat}

# LAW 8. h > 0: exp(6 h) = 3^3 3^3 / (2^2 2^2) = 729 / 16; 729 = 16 + 713
law chain_h_positive:
  {Nat.mul(Pw.self(3n), Pw.self(3n)) == Nat.add(Nat.mul(Pw.self(2n), Pw.self(2n)), 713n) : Nat}

# LAW 9. ... and below noise's: exp(6 h_noise) = 2^6, against 729 / 16: 2^6 * 16 = 729 + 295
law chain_h_below_noise:
  {Nat.mul(Pw.pow(2n, 6n), Nat.mul(Pw.self(2n), Pw.self(2n))) == Nat.add(Nat.mul(Pw.self(3n), Pw.self(3n)), 295n) : Nat}

# Of the four, only the chain has h > 0 and E > 0 (laws 1-9): only it is interesting.

# --- what each objective prefers -----------------------------------------------------------------------

# LAW 10. E alone (maximize predictive information) prefers the loop to the chain, per 6 steps:
# exp(6 E_loop) = 2^6 against exp(6 E_chain) = 2^6 2^2 2^2 / 3^6 (law 7). The loop is larger iff
# 3^6 > 2^2 2^2: 729 = 16 + 713. Rewarding structure alone rewards loops.
law E_alone_prefers_loop:
  {Pw.pow(3n, 6n) == Nat.add(Nat.mul(Pw.self(2n), Pw.self(2n)), 713n) : Nat}

# Surprise alone (novelty; maximize h) prefers noise to the chain: law 9.
# Prediction error alone (the tether; the best predictor's log-loss is h) is lowest, 0, for the constant
# process and the loop (laws 2, 6): prediction alone prefers a dark room or a loop.

# LAW 11. Drive reduction r = D_t - D_t+1 sums to zero over any cycle: on 5 -> 3 -> 4 -> 5 the rises
# (3 -> 4, 4 -> 5) equal the fall (5 -> 3). It cannot prefer one repeating regime over another.
law drive_reduction_cycle_zero:
  {Nat.add(Nat.add(Nat.sub(5n, 3n), Nat.sub(3n, 4n)), Nat.sub(4n, 5n)) == Nat.add(Nat.add(Nat.sub(3n, 5n), Nat.sub(4n, 3n)), Nat.sub(5n, 4n)) : Nat}
