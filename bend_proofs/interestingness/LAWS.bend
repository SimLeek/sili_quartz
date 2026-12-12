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

# --- KL + drive on static input: structure without surprise (user question, 2026-12-11) -------------
#
# Energy as an integrator (decay is ~1/40 of drive per token, negligible within a cycle): with constant
# activity, each token adds a fixed step s = drive - cost |x|; the neuron fires at +2 and resets to 0. In
# whole units (energy x 10), the limit is 20, so a neuron with step s fires every ceil(20 / s) tokens: a
# deterministic cycle. Drive turns a constant neuron into a loop (h = 0, E = log period).

# over = e - 19 (0 when e <= 19): keep e below the limit of 20, reset to 0 at or above it
def It.pick(+e: Nat, over: Nat) -> Nat:
  match over:
    case 0n:
      e
    case 1n+_:
      0n

def It.reset(+e: Nat) -> Nat:
  It.pick(e, Nat.sub(e, 19n))

def It.step(+s: Nat, +e: Nat) -> Nat:
  It.reset(Nat.add(e, s))


# Integrator: energy after k steps of size s from 0, with fire-and-reset at 20 (energy units x 10)
def It.after(+s: Nat, k: Nat) -> Nat:
  match k:
    case 0n:
      0n
    case 1n+p:
      It.step(s, It.after(s, p))

# LAW 12. A neuron with step 5 (energy 0.5 per token) is back at 0 after 4 tokens (it fired at the 4th:
# 20 >= 20), and the state sequence 5, 10, 15, 0 then repeats: a period-4 loop.
law integrator_period_4:
  {It.after(5n, 4n) == 0n : Nat}

# LAW 13. ... and after 8 tokens again: the cycle repeats exactly, so the next state is a function of the
# current one (deterministic), and h = 0 however long the period is.
law integrator_repeats:
  {It.after(5n, 8n) == It.after(5n, 4n) : Nat}

# LAW 14. A second neuron, made different by the KL priors (step 4: period 5), is back at 0 after 5 tokens.
law integrator_period_5:
  {It.after(4n, 5n) == 0n : Nat}

# LAW 15. The pair (period 4, period 5) is back at (0, 0) after lcm(4, 5) = 20 tokens (the first such
# token: checked in Python over 1..20; law 16 shows one earlier candidate failing).
law pair_back_at_lcm:
  {Nat.add(It.after(5n, 20n), It.after(4n, 20n)) == 0n : Nat}

# LAW 16. At 10 tokens the pair is not back at (0, 0): the step-5 neuron is at 10 (two tokens into its
# third cycle), so the joint period is longer than either neuron's.
law pair_not_back_at_10:
  {It.after(5n, 10n) == 10n : Nat}

# So diverse neurons (what the KL priors produce) turn short loops into one long joint loop: E grows as
# log lcm(periods), a rich interior, while h stays 0 on static input (laws 13, 6). Surprise has to come
# from new input (the world, through actions) or from energy's noise term, which is unstructured (law 4).
