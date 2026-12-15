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
