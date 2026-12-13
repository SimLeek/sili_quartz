import Base

# LAWS: learning progress of a self-predictor as the reward for "interesting" (user, 2026-12-11).
#
# A predictor of the agent's own next state (its activity, or what it sees) scores each step by its error;
# learning progress (LP) is the fall in its error from one window to the next (Schmidhuber's compression
# progress, Oudeyer's learning progress). The predictor here is the simplest that learns: order-1
# counting, over binary symbols. After symbol x it predicts the symbol that has followed x more often so
# far (ties: 0), then counts the pair. Errors are counted per 12-step window (lcm of the periods below).
#
# Processes (by id): 0 constant (a dark room); 1 loop 0101..; 2 0011.. (period 4: noise to an order-1
# predictor, every transition equally often); 3 sticky chain 000111..; 4 the chain for 36 steps, then the
# loop (moving on to new structure).

# --- small arithmetic on Nat (1 = true, 0 = false) ---------------------------------------------------

def Nx.isz(+n: Nat) -> Nat:
  match n:
    case 0n:
      1n
    case 1n+_:
      0n

def Nx.not(+b: Nat) -> Nat:
  Nat.sub(1n, b)

def Nx.eq(+a: Nat, +b: Nat) -> Nat:
  Nx.isz(Nat.add(Nat.sub(a, b), Nat.sub(b, a)))

def Nx.gt(+a: Nat, +b: Nat) -> Nat:
  Nx.not(Nx.isz(Nat.sub(a, b)))

# t mod m, by counting up from 0
def Md.step(+k: Nat, +m: Nat) -> Nat:
  Nat.mul(Nat.add(k, 1n), Nx.not(Nx.eq(Nat.add(k, 1n), m)))

def Md.mod(+m: Nat, t: Nat) -> Nat:
  match t:
    case 0n:
      0n
    case 1n+q:
      Md.step(Md.mod(m, q), m)

# --- the processes ---------------------------------------------------------------------------------------

def Sq.loop(+t: Nat) -> Nat:
  Md.mod(2n, t)

def Sq.chain(+t: Nat) -> Nat:
  Nx.gt(Md.mod(6n, t), 2n)

# the chain before step 36, the loop from then on
def Sq.switch(+t: Nat) -> Nat:
  Nat.add(Nat.mul(Nx.isz(Nat.sub(Nat.add(t, 1n), 36n)), Sq.chain(t)),
          Nat.mul(Nx.not(Nx.isz(Nat.sub(Nat.add(t, 1n), 36n))), Sq.loop(t)))

def Sq.a3(s: Nat, +t: Nat) -> Nat:
  match s:
    case 0n:
      Sq.chain(t)
    case 1n+_:
      Sq.switch(t)

def Sq.a2(r: Nat, +t: Nat) -> Nat:
  match r:
    case 0n:
      Nx.gt(Md.mod(4n, t), 1n)
    case 1n+s:
      Sq.a3(s, t)

def Sq.a1(q: Nat, +t: Nat) -> Nat:
  match q:
    case 0n:
      Sq.loop(t)
    case 1n+r:
      Sq.a2(r, t)

# symbol of process p at step t
def Sq.at(p: Nat, +t: Nat) -> Nat:
  match p:
    case 0n:
      0n
    case 1n+q:
      Sq.a1(q, t)

# --- the order-1 counting predictor -----------------------------------------------------------------------

# whether step q's pair (s_q, s_q+1) is (x, y)
def Pr.hit(+p: Nat, +x: Nat, +y: Nat, +q: Nat) -> Nat:
  Nat.mul(Nx.eq(Sq.at(p, q), x), Nx.eq(Sq.at(p, Nat.add(q, 1n)), y))

# how often x was followed by y in steps i .. i+n-1 (counting up: a pattern variable is used once, the
# index i is a copyable parameter)
def Pr.cntFrom(+p: Nat, +x: Nat, +y: Nat, n: Nat, +i: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n+r:
      Nat.add(Pr.hit(p, x, y, i), Pr.cntFrom(p, x, y, r, Nat.add(i, 1n)))

# ... in steps 0 .. t-1
def Pr.cnt(+p: Nat, +x: Nat, +y: Nat, +t: Nat) -> Nat:
  Pr.cntFrom(p, x, y, t, 0n)

def Pr.predx(+p: Nat, +t: Nat, +x: Nat) -> Nat:
  Nx.gt(Pr.cnt(p, x, 1n, t), Pr.cnt(p, x, 0n, t))

# the prediction of s_t+1 made at step t
def Pr.pred(+p: Nat, +t: Nat) -> Nat:
  Pr.predx(p, t, Sq.at(p, t))

def Pr.err(+p: Nat, +t: Nat) -> Nat:
  Nx.not(Nx.eq(Pr.pred(p, t), Sq.at(p, Nat.add(t, 1n))))

# errors at steps a .. a+n-1
def Pr.errs(+p: Nat, n: Nat, +a: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n+r:
      Nat.add(Pr.err(p, a), Pr.errs(p, r, Nat.add(a, 1n)))

# errors in 12-step window w
def Pr.win(+p: Nat, +w: Nat) -> Nat:
  Pr.errs(p, 12n, Nat.mul(w, 12n))

# --- laws ------------------------------------------------------------------------------------------------

# LAW 1. The dark room: no errors in any window, so no progress, ever.
law constant_no_progress:
  {Nat.add(Pr.win(0n, 0n), Nat.add(Pr.win(0n, 1n), Pr.win(0n, 2n))) == 0n : Nat}

# LAW 2. Noise to the predictor (0011..): 9 errors in every window, so no progress, ever: no reward for a
# Boltzmann brain or a noisy TV.
law noise_no_progress_1:
  {Pr.win(2n, 1n) == Pr.win(2n, 0n) : Nat}

law noise_no_progress_2:
  {Pr.win(2n, 2n) == 9n : Nat}

# LAW 3. A loop pays once: 1 error in the first window, none after. Progress 1, then 0.
law loop_pays_once:
  {Nat.add(Pr.win(1n, 0n), Nat.add(Pr.win(1n, 1n), Pr.win(1n, 2n))) == 1n : Nat}

# LAW 4. The chain also pays once: 5 errors, then 4 in every window. Progress 1, then 0; the 4 errors that
# remain are its surprise (h > 0), which no amount of order-1 learning removes.
law chain_first_window:
  {Pr.win(3n, 0n) == 5n : Nat}

law chain_settles:
  {Nat.add(Pr.win(3n, 1n), Pr.win(3n, 2n)) == 8n : Nat}

# So staying anywhere, interesting or not, pays nothing once learned (laws 1-4): learning progress does
# not reward being in a state, it rewards moving on to new learnable structure.

# LAW 5. Moving on costs first: when the chain switches to the loop (window 3), the errors jump from 4 to
# 12, progress -8 ...
law switch_dip:
  {Pr.win(4n, 3n) == Nat.add(Pr.win(4n, 2n), 8n) : Nat}

# LAW 6. ... and pays after: 12 -> 1 -> 0, progress +11 and +1.
law switch_recovery:
  {Pr.win(4n, 3n) == Nat.add(Pr.win(4n, 4n), 11n) : Nat}

# LAW 7. It cannot be farmed: progress telescopes. Over the six windows (5, 4, 4, 12, 1, 0) the falls
# (1 + 11 + 1 = 13) equal the rises (8) plus the first window minus the last (5 - 0): the total is what
# the predictor learned, so un-learning and re-learning in a cycle gains nothing.
law progress_telescopes:
  {Nat.add(Nat.add(Nat.sub(Pr.win(4n, 0n), Pr.win(4n, 1n)), Nat.sub(Pr.win(4n, 3n), Pr.win(4n, 4n))),
           Nat.sub(Pr.win(4n, 4n), Pr.win(4n, 5n)))
   == Nat.add(Nat.sub(Pr.win(4n, 3n), Pr.win(4n, 2n)), Nat.sub(Pr.win(4n, 0n), Pr.win(4n, 5n))) : Nat}

# Laws 5-6: the cost of new structure comes one window before its payoff. An agent whose credit horizon is
# shorter than the time to learn the new structure sees mostly the -8, so it avoids new structure: a dark
# room again, through myopia. Learning progress as a reward needs a credit horizon at least as long as
# learning takes; where it cannot be, a critic has to carry the delayed payoff (the critic + predictor
# arm's reason to exist).

# --- is a penalty for zero progress needed to leave a learned stable region? (user, 2026-12-11) ---------
#
# Values per 12-step window, discount gamma per window. Staying in a learned region: progress 0 each window;
# with a zero-progress (boredom) penalty b, -b each window: V_stay = -b / (1 - gamma). Switching to new
# structure (laws 5, 6): progress -8, +11, +1, then 0 forever once learned (penalized again):
# V_switch = -8 + 11 gamma + gamma^2 - b gamma^3 / (1 - gamma). Whole numbers: both sides scaled by a common
# denominator, negatives moved across.

# LAW 8. A flat penalty on every step changes nothing. Advantage A = r + gamma V' - V with gamma = 1/2;
# a cost c on every step lowers every value by c / (1 - gamma) = 2c. With r = 3, V = 10, V' = 8, c = 1:
# 2A = 2r + V' - 2V, and with the cost 2A_c = 2(r - c) + (V' - 2c) - 2(V - 2c): equal, as
# (2r + V') + 2(V - 2c) == (2(r - c) + (V' - 2c)) + 2V (14 + 16 = 10 + 20). Only a penalty that depends on
# the state (e.g. only at zero progress) can move the policy.
law flat_penalty_changes_nothing:
  {Nat.add(Nat.add(Nat.mul(2n, 3n), 8n), Nat.mul(2n, Nat.sub(10n, Nat.mul(2n, 1n))))
   == Nat.add(Nat.add(Nat.mul(2n, Nat.sub(3n, 1n)), Nat.sub(8n, Nat.mul(2n, 1n))), Nat.mul(2n, 10n)) : Nat}

# LAW 9. A myopic agent (gamma = 0: only the next window counts) leaves only if the penalty exceeds the
# dip: V_stay = -b, V_switch = -8, so it needs b > 8 (b = 9: 9 = 8 + 1), more than most of the learning
# signal: it would also push the agent off learned, useful states.
law myopic_needs_penalty_above_dip:
  {9n == Nat.add(8n, 1n) : Nat}

# LAW 10. At gamma = 1/2 with no penalty the agent stays: V_switch = -8 + 11/2 + 1/4 = -9/4 < 0 = V_stay
# (x4: 22 + 1 + 9 = 32).
law half_gamma_no_penalty_stays:
  {Nat.add(Nat.add(Nat.mul(11n, 2n), 1n), 9n) == Nat.mul(8n, 4n) : Nat}

# LAW 11. At gamma = 1/2 a small penalty is enough: V_switch - V_stay = (7b - 9) / 4, so b > 9/7. b = 2:
# 7 * 2 = 9 + 5 (leaves); b = 1: 9 = 7 * 1 + 2 (stays).
law half_gamma_penalty_2_leaves:
  {Nat.mul(7n, 2n) == Nat.add(9n, 5n) : Nat}

law half_gamma_penalty_1_stays:
  {9n == Nat.add(Nat.mul(7n, 1n), 2n) : Nat}

# LAW 12. The alternative: a longer critic horizon and no penalty. At gamma = 3/4, V_switch = -8 + 33/4 +
# 9/16 = 13/16 > 0 = V_stay (x16: 132 + 9 = 128 + 13): the agent leaves on learning progress alone.
law long_horizon_leaves_without_penalty:
  {Nat.add(Nat.mul(132n, 1n), 9n) == Nat.add(Nat.mul(8n, 16n), 13n) : Nat}

# LAW 13. The horizon threshold lies between gamma = 2/3 and 7/10 per window (the root of
# gamma^2 + 11 gamma - 8 = 0, about 0.685). At 2/3 the agent stays: -8 + 22/3 + 4/9 = -2/9 (x9: 66 + 4 + 2 = 72) ...
law threshold_above_two_thirds:
  {Nat.add(Nat.add(66n, 4n), 2n) == 72n : Nat}

# LAW 14. ... at 7/10 it leaves: -8 + 77/10 + 49/100 = 19/100 (x100: 770 + 49 = 800 + 19). Per step, with
# 12-step windows, gamma > 0.685^(1/12), about 0.969: a horizon of about 32 steps.
law threshold_below_seven_tenths:
  {Nat.add(770n, 49n) == Nat.add(800n, 19n) : Nat}

# So a zero-progress penalty is not needed if the critic's horizon covers the learning time (laws 12-14),
# which is what the critic + predictor arm sets from the measured learning time. A penalty does the same
# job for a short horizon (law 11) but must be sized to the dip and also penalizes learned, useful states;
# a flat penalty does nothing (law 8).

# --- the value algebra, computed (review 2026-12-13) ---------------------------------------------------
#
# Laws 9-14 check numbers derived by hand; an error in the derivation would pass them. Here the values are
# computed from the predictor's own windows (laws 5-6: the dip and the two recoveries come from Pr.win), and
# only gamma = p / q and the penalty b are inputs. Leaving beats staying iff V_switch > V_stay, with
#   V_switch = -dip + r1 gamma + r2 gamma^2 - b gamma^3 / (1 - gamma),   V_stay = -b / (1 - gamma);
# times q^2 (q - p) > 0 both sides are whole: leave iff pos > neg, with
#   pos = r1 p q (q - p) + r2 p^2 (q - p) + b q^3,   neg = dip q^2 (q - p) + b p^3.
# "leaves": neg + 1 - pos == 0 (pos > neg); "stays": pos - neg == 0 (pos <= neg), in truncated subtraction.

def Val.dip() -> Nat:
  Nat.sub(Pr.win(4n, 3n), Pr.win(4n, 2n))

def Val.r1() -> Nat:
  Nat.sub(Pr.win(4n, 3n), Pr.win(4n, 4n))

def Val.r2() -> Nat:
  Nat.sub(Pr.win(4n, 4n), Pr.win(4n, 5n))

def Val.pos(+p: Nat, +q: Nat, +b: Nat) -> Nat:
  Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.mul(Val.r1(), p), q), Nat.sub(q, p)),
                  Nat.mul(Nat.mul(Nat.mul(Val.r2(), p), p), Nat.sub(q, p))),
          Nat.mul(b, Nat.mul(q, Nat.mul(q, q))))

def Val.neg(+p: Nat, +q: Nat, +b: Nat) -> Nat:
  Nat.add(Nat.mul(Nat.mul(Val.dip(), Nat.mul(q, q)), Nat.sub(q, p)), Nat.mul(b, Nat.mul(p, Nat.mul(p, p))))

# LAW 15 (law 9, computed). Myopic (gamma = 0/1): a penalty of 9 leaves, 8 does not (the dip is 8).
law value_myopic_9_leaves:
  {Nat.sub(Nat.add(Val.neg(0n, 1n, 9n), 1n), Val.pos(0n, 1n, 9n)) == 0n : Nat}

law value_myopic_8_stays:
  {Nat.sub(Val.pos(0n, 1n, 8n), Val.neg(0n, 1n, 8n)) == 0n : Nat}

# LAW 16 (laws 10-11, computed). gamma = 1/2: no penalty stays, b = 1 stays, b = 2 leaves.
law value_half_0_stays:
  {Nat.sub(Val.pos(1n, 2n, 0n), Val.neg(1n, 2n, 0n)) == 0n : Nat}

law value_half_1_stays:
  {Nat.sub(Val.pos(1n, 2n, 1n), Val.neg(1n, 2n, 1n)) == 0n : Nat}

law value_half_2_leaves:
  {Nat.sub(Nat.add(Val.neg(1n, 2n, 2n), 1n), Val.pos(1n, 2n, 2n)) == 0n : Nat}

# LAW 17 (laws 12-14, computed). No penalty: gamma = 2/3 stays, 7/10 and 3/4 leave. The threshold is in
# (2/3, 7/10): the root of the sequence's own -dip + r1 gamma + r2 gamma^2 (0.685 for this one, not verified
# beyond the interval).
law value_two_thirds_stays:
  {Nat.sub(Val.pos(2n, 3n, 0n), Val.neg(2n, 3n, 0n)) == 0n : Nat}

law value_seven_tenths_leaves:
  {Nat.sub(Nat.add(Val.neg(7n, 10n, 0n), 1n), Val.pos(7n, 10n, 0n)) == 0n : Nat}

law value_three_quarters_leaves:
  {Nat.sub(Nat.add(Val.neg(3n, 4n, 0n), 1n), Val.pos(3n, 4n, 0n)) == 0n : Nat}

# LAW 18. The general condition: a threshold below gamma = 1 exists iff the recoveries exceed the dip (as
# gamma -> 1, V_switch -> r1 + r2 - dip with no penalty). Here 11 + 1 > 8; by law 7 that excess is the
# errors learned away (4 per window), so it holds for any switch to structure the predictor can learn.
law value_recovery_exceeds_dip:
  {Nat.sub(Nat.add(Val.dip(), 1n), Nat.add(Val.r1(), Val.r2())) == 0n : Nat}
