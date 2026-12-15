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
