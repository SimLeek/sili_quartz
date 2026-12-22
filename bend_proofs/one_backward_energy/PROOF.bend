import ./LAWS.bend as Laws
import ../lib/NAT.bend as Arith
import Base

def Laws.one_backward_sees_the_sum(j):
  {==}

def Laws.adam_step_needs_the_split():
  {==}

# j (l t + m e) -> j (l t) + j (m e), then j (l t) -> l (j t) and j (m e) -> m (j e).
def Laws.sgd_mixes_into_one_cotangent(j, t, e, l, m):
  %Arith.mul_distrib_l(j, Nat.mul(l, t), Nat.mul(m, e)) : {Nat.add(Nat.mul(l, Nat.mul(j, t)), Nat.mul(m, Nat.mul(j, e))) == _ : Nat}
  %Arith.mul_swap_l(l, j, t) : {Nat.add(Nat.mul(l, Nat.mul(j, t)), Nat.mul(m, Nat.mul(j, e))) == Nat.add(_, Nat.mul(j, Nat.mul(m, e))) : Nat}
  %Arith.mul_swap_l(m, j, e) : {Nat.add(Nat.mul(l, Nat.mul(j, t)), Nat.mul(m, Nat.mul(j, e))) == Nat.add(Nat.mul(l, Nat.mul(j, t)), _) : Nat}
  {==}

def Laws.pair_channels_split_the_sum(j, t, e):
  Arith.mul_distrib_l(j, t, e)

def Laws.pair_costs_two_backwards(L):
  %Arith.add_zero(L) : {Nat.mul(2n, L) == Nat.add(L, _) : Nat}
  {==}

def Laws.local_energy_drops_earlier_layers():
  {==}

def main() -> Nat:
  Laws.Ob.step(4n, 0n)
