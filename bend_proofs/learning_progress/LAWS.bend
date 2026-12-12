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
