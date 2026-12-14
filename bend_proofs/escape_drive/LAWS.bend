import Base

# LAWS: why a stuck agent needs a tonic drive floor, and why phasic frustration alone can leave it stuck
# forever (user, 2026-12-14: "the AI should be able to escape even a trap it forgot").
#
# Setting. The agent is stuck on a screen that a finite action sequence leaves (the death screen: Tab then
# Space). Its policy no longer produces that sequence; twitches are what remain. A twitch column charges by
# its drive each period and fires when its charge reaches a fixed threshold (sili_quartz/rl/twitch.py:
# energy fires at 2, then 0). So the number of twitches is set by the TOTAL charge the drive delivers.
#
# Frustration bursts (FrustrationBursts) decay: each period's drive is a fixed fraction d/(d+e) of the
# previous one (exp(-t/60 s) within a burst, 0.6x per further burst), and once the critic expects the
# stuck state no new burst starts. Tonic drive (LC, --tonic) has a floor while nothing is learned.

# --- powers and the geometric sum ---------------------------------------------------------------------

def Pw(+x: Nat, n: Nat) -> Nat:
  match n:
    case 0n:
      1n
    case 1n+p:
      Nat.mul(x, Pw(x, p))

# S(n) = sum over t < n of d^t (d+e)^(n-1-t)
def Geo(+d: Nat, +e: Nat, n: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n++p:
      Nat.add(Pw(Nat.add(d, e), p), Nat.mul(d, Geo(d, e, p)))

# Law 1, the geometric sum: e S(n) + d^n = (d+e)^n for every n.
#
# Necessity (decaying drive). A drive that starts at c and keeps the fraction r = d/(d+e) of itself each
# period delivers c (1 + r + ... + r^(n-1)) = c S(n) / (d+e)^(n-1) in n periods, and by law 1
# e S(n) <= (d+e)^n, so that total is below c (d+e) / e = c / (1 - r) however long the agent stays stuck.
# Bounded charge means boundedly many twitches: if none of those few produces the escape, the agent is
# stuck forever, with positive probability.
#
# Sufficiency (floor). Stuck with stay weight q = d and escape weight a = e each period: after n periods
# the still-stuck mass is q^n and the escaped mass a S(n), and law 1 says they make up the whole (q+a)^n.
law geo_sum:
  for +d: Nat
  for +e: Nat
  for +n: Nat
  {Nat.add(Nat.mul(e, Geo(d, e, n)), Pw(d, n)) == Pw(Nat.add(d, e), n) : Nat}

# --- a floor fires forever ------------------------------------------------------------------------------

# A twitch column with a constant drive of 1 per period, firing at 2 and resetting to 0 (energy's rule):
# Fires(n, e) counts fires over n periods starting with charge e (0 or 1).
def Fires(n: Nat, e: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n+p:
      match e:
        case 0n:
          Fires(p, 1n)
        case 1n+_:
          1n+Fires(p, 0n)

def Dbl(n: Nat) -> Nat:
  match n:
    case 0n:
      0n
    case 1n+p:
      1n+1n+Dbl(p)

# Law 2: under a constant floor the column fires once every 2 periods, for every n: twitches never stop,
# so a per-twitch chance of escape p > 0 leaves the agent stuck after k twitches with probability
# (1 - p)^k, which goes to 0.
law floor_fires_forever:
  for +n: Nat
  {Fires(Dbl(n), 0n) == n : Nat}
