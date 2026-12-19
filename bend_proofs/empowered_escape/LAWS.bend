import Base

# LAWS: why a stuck agent needs a per-action effect reward (empowerment) to escape a multi-step trap
# quickly, with a one-turn credit horizon (user, 2026-12-14).
#
# Setting. Leaving the trap takes L right picks in a row (the death screen: mouse onto Respawn, then
# click; or Tab, then Enter). Each pick is right with chance 1/x, and a wrong pick undoes the progress
# (the mouse twitches off the button, the highlight goes). x is how many choices the explorer spreads
# over: every action for uniform twitches (x = A), only the actions that change the screen for an
# explorer trained on their effect (x = e). Write A = e m: m is how many actions there are per
# effective one.

def Pw(+x: Nat, n: Nat) -> Nat:
  match n:
    case 0n:
      1n
    case 1n+p:
      Nat.mul(x, Pw(x, p))

# Esc(x, L): expected picks to land L right picks in a row.
def Esc(+x: Nat, n: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n+p:
      Nat.mul(x, Nat.add(Esc(x, p), 1n))

# Law 1, Esc is that expectation (first-step analysis). To get L+1 in a row: get L in a row (Esc(x, L)
# picks), pick once more (1); with chance k/x, x = 1 + k, it was wrong and the whole Esc(x, L+1) starts
# over: E' = E + 1 + (k/x) E', times x.
law restart:
  for +k: Nat
  for +n: Nat
  {Nat.mul(1n+k, Esc(1n+k, 1n+n)) == Nat.add(Nat.mul(1n+k, Nat.add(Esc(1n+k, n), 1n)), Nat.mul(k, Esc(1n+k, 1n+n))) : Nat}

# Law 2, closed form: Esc(x, L) = x + x^2 + ... + x^L, so it holds the summand x^L.
law adds_power:
  for +x: Nat
  for +n: Nat
  {Esc(x, 1n+n) == Nat.add(Esc(x, n), Pw(x, 1n+n)) : Nat}

# Law 3: (e m)^L = e^L m^L. Uniform twitches (x = e m) wait at least (e m)^L picks (law 2); the
# effect-trained explorer (x = e) waits e + ... + e^L <= L e^L. The ratio is at least m^L / L:
# exponential in the trap's length.
law pow_split:
  for +e: Nat
  for +m: Nat
  for +n: Nat
  {Pw(Nat.mul(e, m), n) == Nat.mul(Pw(e, n), Pw(m, n)) : Nat}

# --- trying each option once, instead of drawing with replacement -------------------------------------

# Tri(n) = 1 + 2 + ... + n
def Tri(n: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n++p:
      Nat.add(1n+p, Tri(p))

# Law 4: 2 (1 + ... + e) = e (e + 1). An explorer that remembers which of e options it has tried in a
# state, and tries an untried one, finds the right one at position (e + 1) / 2 on average (the mean of
# 1..e); drawing with replacement takes e. Per step of the trap the saving is a factor 2e / (e + 1) < 2,
# so over L steps at most 2^L: exponential, but with base below 2, against m^L for the effect reward.
law no_repeat:
  for +n: Nat
  {Nat.add(Tri(n), Tri(n)) == Nat.mul(n, 1n+n) : Nat}

# --- when to gate the prediction (user, 2026-12-15) -----------------------------------------------------

# The probe-form reward sums, over the predicted cells, how well each action's predicted change matches the
# real one. Cell c adds signal s_c (the covariance of its predicted change with the real change) and noise
# v_c (its error variance); for Gaussian noise the reward ranks effective over ineffective actions better
# as the summed SNR S^2 / V grows (ranking error Phi(-S / sqrt(2V))), which raises the trap gain g.
# Law 5a: (a + b)^2 = a^2 + ((a + a) b + b^2).
law sq_expand:
  for +a: Nat
  for +b: Nat
  {Nat.mul(Nat.add(a, b), Nat.add(a, b)) == Nat.add(Nat.mul(a, a), Nat.add(Nat.mul(Nat.add(a, a), b), Nat.mul(b, b))) : Nat}

# Law 5: (a + b)^2 V = a^2 V + (2 a b + b^2) V. So a cell (b, w) joins a set (a, V) for the better iff
# (a + b)^2 / (V + w) > a^2 / V, iff 2 a b V + b^2 V > a^2 w (a^2 V cancels). The gate is that
# inequality, not "the cell beats copy": a cell with b > 0 is worth adding whenever its own b / w is
# above about a / (2 V), half the set's signal per unit noise, however far its error is above copy's.
# A cell with b <= 0 (its predicted change does not follow the real one) never is.
law snr_gain:
  for +a: Nat
  for +b: Nat
  for +V: Nat
  {Nat.mul(Nat.mul(Nat.add(a, b), Nat.add(a, b)), V) == Nat.add(Nat.mul(Nat.mul(a, a), V), Nat.mul(Nat.add(Nat.mul(Nat.add(a, a), b), Nat.mul(b, b)), V)) : Nat}
