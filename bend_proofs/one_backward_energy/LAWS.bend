import Base

# LAWS: can energy's gradient be kept out of Adam with ONE backward (user, 2026-12-20)?
# The training step wants two things from the backward: the task's gradient alone (for Adam's moments)
# and energy's gradient alone (applied as plain SGD). Energy's gradient enters the backward at its sites
# as a cotangent e computed in the forward (setpoint error, wake, KL: none of them read the task's
# gradient), the task's as cotangent t at the loss. A backward is a vector-Jacobian product: here one
# whole numbers' Jacobian j stands for the chain J1^T ... JL^T (a product of linear maps is linear), and
# the backward of cotangent c is j c. What the laws settle:
#
# A. Cannot (laws 1-2). A plain backward carries ONE cotangent, so it returns j (t + e): splits with the
#    same sum give the same result (law 1), while Adam on the task part plus SGD on energy's gives
#    different updates for them (law 2). No function of the single backward's output computes the step.
#    This is linear algebra, not a PyTorch limit.
# B. Can, if both were SGD (law 3): lr j t + lr_e j e = j (lr t + lr_e e), one backward with the mixed
#    cotangent. The split is forced only by Adam's nonlinearity (energy in Adam is what moved v).
# C. Can, exactly (laws 4-5): the backward is linear, so one traversal carrying both cotangents as a pair
#    returns (j t, j e): each channel is what its own backward gives, and the channels sum to the single
#    combined backward (law 4). It does the same products: L layers x 2 channels = 2 backwards of L (law 5);
#    it saves the second traversal and the retained graph, not the arithmetic.
# D. Not the same thing (law 6). Applying energy's gradient to the site's own input weights only (local,
#    no backward) drops what reaches earlier layers: j e there, 0 locally.

def Ob.sign(x: Nat) -> Nat:
  match x:
    case 0n:
      0n
    case 1n+p:
      1n

def Ob.dist(+a: Nat, +b: Nat) -> Nat:
  Nat.add(Nat.sub(a, b), Nat.sub(b, a))

# one step, lr = lr_e = 1: Adam on the task's gradient (its first step is the sign, m / sqrt(v) = g / |g|),
# plain SGD on energy's
def Ob.step(t: Nat, e: Nat) -> Nat:
  Nat.add(Ob.sign(t), e)

# --- A. one cotangent cannot be split -------------------------------------------------------------------

# LAW 1. Task 4 with energy 0, and task 0 with energy 4: the same single backward, for every Jacobian j.
law one_backward_sees_the_sum:
  for +j: Nat
  {Nat.mul(j, Nat.add(4n, 0n)) == Nat.mul(j, Nat.add(0n, 4n)) : Nat}

# LAW 2. Their steps differ (1 against 4), so the step is no function of that backward.
law adam_step_needs_the_split:
  {Ob.dist(Ob.step(4n, 0n), Ob.step(0n, 4n)) == 3n : Nat}

# --- B. both SGD: one backward suffices ------------------------------------------------------------------

# LAW 3. lr (j t) + lr_e (j e) = j (lr t + lr_e e), for every j, t, e, lr, lr_e.
law sgd_mixes_into_one_cotangent:
  for +j: Nat
  for +t: Nat
  for +e: Nat
  for +l: Nat
  for +m: Nat
  {Nat.add(Nat.mul(l, Nat.mul(j, t)), Nat.mul(m, Nat.mul(j, e))) == Nat.mul(j, Nat.add(Nat.mul(l, t), Nat.mul(m, e))) : Nat}

# --- C. one traversal, two channels --------------------------------------------------------------------------

# LAW 4. The paired backward's channels j t and j e sum to the combined backward j (t + e), for every
# j, t, e: they are its exact split.
law pair_channels_split_the_sum:
  for +j: Nat
  for +t: Nat
  for +e: Nat
  {Nat.add(Nat.mul(j, t), Nat.mul(j, e)) == Nat.mul(j, Nat.add(t, e)) : Nat}

# LAW 5. Products: L layers x 2 channels = L + L (two backwards), for every L.
law pair_costs_two_backwards:
  for +L: Nat
  {Nat.mul(2n, L) == Nat.add(L, L) : Nat}

# --- D. local energy is a different update --------------------------------------------------------------------

# LAW 6. An earlier layer with Jacobian 2 under energy cotangent 3: backpropagated it gets 6, locally 0.
law local_energy_drops_earlier_layers:
  {Ob.dist(Nat.mul(2n, 3n), 0n) == 6n : Nat}
