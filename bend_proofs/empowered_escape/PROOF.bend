import ./LAWS.bend as Laws
import ../lib/NAT.bend as Arith
import Base

# PROOF of LAWS.bend. Rewrites run right-to-left (see ../lib/NAT.bend).

# restart: both sides unfold to the same normal form.
def Laws.restart(k, n):
  {==}

# adds_power, induction on n, with E = Esc(x, p), P = Pw(x, 1+p), F = Esc(x, 1+p) = x (E + 1):
#   x (F + 1) = x ((E + P) + 1)       induction hypothesis
#             = x ((E + 1) + P)       swap the addends
#             = x (E + 1) + x P       distribute x
#             = F + x P
def Laws.adds_power(x, n):
  match n:
    case 0n:
      {==}
    case 1n++p:
      %Equal.sym(Nat, Laws.Esc(x, 1n+p), Nat.add(Laws.Esc(x, p), Laws.Pw(x, 1n+p)), Laws.adds_power(x, p)) : {Nat.mul(x, Nat.add(_, 1n)) == Nat.add(Laws.Esc(x, 1n+p), Nat.mul(x, Laws.Pw(x, 1n+p))) : Nat}
      %Arith.add_swap_r(Laws.Esc(x, p), 1n, Laws.Pw(x, 1n+p)) : {Nat.mul(x, _) == Nat.add(Laws.Esc(x, 1n+p), Nat.mul(x, Laws.Pw(x, 1n+p))) : Nat}
      %Arith.mul_distrib_l(x, Nat.add(Laws.Esc(x, p), 1n), Laws.Pw(x, 1n+p)) : {_ == Nat.add(Laws.Esc(x, 1n+p), Nat.mul(x, Laws.Pw(x, 1n+p))) : Nat}
      {==}

# pow_split, induction on n, with Pe = e^p, Pm = m^p:
#   (e m) (e m)^p = (e m) (Pe Pm)      induction hypothesis
#                 = e (m (Pe Pm))      reassociate
#                 = e (Pe (m Pm))      swap the factors
#                 = (e Pe) (m Pm)      reassociate
def Laws.pow_split(e, m, n):
  match n:
    case 0n:
      {==}
    case 1n++p:
      %Equal.sym(Nat, Laws.Pw(Nat.mul(e, m), p), Nat.mul(Laws.Pw(e, p), Laws.Pw(m, p)), Laws.pow_split(e, m, p)) : {Nat.mul(Nat.mul(e, m), _) == Nat.mul(Nat.mul(e, Laws.Pw(e, p)), Nat.mul(m, Laws.Pw(m, p))) : Nat}
      %Equal.sym(Nat, Nat.mul(Nat.mul(e, m), Nat.mul(Laws.Pw(e, p), Laws.Pw(m, p))), Nat.mul(e, Nat.mul(m, Nat.mul(Laws.Pw(e, p), Laws.Pw(m, p)))), Arith.mul_assoc(e, m, Nat.mul(Laws.Pw(e, p), Laws.Pw(m, p)))) : {_ == Nat.mul(Nat.mul(e, Laws.Pw(e, p)), Nat.mul(m, Laws.Pw(m, p))) : Nat}
      %Arith.mul_swap_l(Laws.Pw(e, p), m, Laws.Pw(m, p)) : {Nat.mul(e, _) == Nat.mul(Nat.mul(e, Laws.Pw(e, p)), Nat.mul(m, Laws.Pw(m, p))) : Nat}
      %Arith.mul_assoc(e, Laws.Pw(e, p), Nat.mul(m, Laws.Pw(m, p))) : {_ == Nat.mul(Nat.mul(e, Laws.Pw(e, p)), Nat.mul(m, Laws.Pw(m, p))) : Nat}
      {==}

def main() -> Nat:
  Laws.Esc(3n, 2n)

# no_repeat, induction on n, with T = Tri(p), M = p (1+p):
#   ((1+p) + T) + ((1+p) + T) = ((1+p) + (1+p)) + (T + T)   regroup
#                             = ((1+p) + (1+p)) + M          induction hypothesis
#                             = (1+p) + ((1+p) + M)          reassociate
#   right side (1+p)(2+p) = (2+p) + p (2+p) = (2+p) + (p + M)
#   both sides then reduce to 1 + 1 + (p + (p + M)) after pulling a successor out of p + (1 + .)
def Laws.no_repeat(n):
  match n:
    case 0n:
      {==}
    case 1n++p:
      %Arith.add_middle_swap(1n+p, 1n+p, Laws.Tri(p), Laws.Tri(p)) : {_ == Nat.mul(1n+p, 1n+1n+p) : Nat}
      %Equal.sym(Nat, Nat.add(Laws.Tri(p), Laws.Tri(p)), Nat.mul(p, 1n+p), Laws.no_repeat(p)) : {Nat.add(Nat.add(1n+p, 1n+p), _) == Nat.mul(1n+p, 1n+1n+p) : Nat}
      %Arith.add_assoc_sym(1n+p, 1n+p, Nat.mul(p, 1n+p)) : {_ == Nat.mul(1n+p, 1n+1n+p) : Nat}
      %Arith.mul_succ_r_sym(p, 1n+p) : {Nat.add(1n+p, Nat.add(1n+p, Nat.mul(p, 1n+p))) == Nat.add(1n+1n+p, _) : Nat}
      %Arith.add_succ_r_sym(p, Nat.add(p, Nat.mul(p, 1n+p))) : {1n+_ == Nat.add(1n+1n+p, Nat.add(p, Nat.mul(p, 1n+p))) : Nat}
      {==}
