import ./LAWS.bend as Laws
import ../lib/NAT.bend as Arith
import Base

# PROOF of LAWS.bend. Rewrites run right-to-left (see ../lib/NAT.bend).
#
# geo_sum, induction on n, with b = d + e, B = b^p, G = S(p), D = d^p:
#   e (B + d G) + d D = (e B + e (d G)) + d D      distribute e
#                     = (e B + d (e G)) + d D      swap the factors
#                     = e B + (d (e G) + d D)      reassociate
#                     = e B + d (e G + D)          factor d
#                     = e B + d B                  induction hypothesis
#                     = (d + e) B                  factor B (commuted)

def Laws.geo_sum(d, e, n):
  match n:
    case 0n:
      %Equal.sym(Nat, Nat.mul(e, 0n), 0n, Arith.mul_zero_r(e)) : {Nat.add(_, 1n) == 1n : Nat}
      {==}
    case 1n++p:
      %Arith.mul_distrib_l(e, Laws.Pw(Nat.add(d, e), p), Nat.mul(d, Laws.Geo(d, e, p))) : {Nat.add(_, Nat.mul(d, Laws.Pw(d, p))) == Nat.mul(Nat.add(d, e), Laws.Pw(Nat.add(d, e), p)) : Nat}
      %Arith.mul_swap_l(d, e, Laws.Geo(d, e, p)) : {Nat.add(Nat.add(Nat.mul(e, Laws.Pw(Nat.add(d, e), p)), _), Nat.mul(d, Laws.Pw(d, p))) == Nat.mul(Nat.add(d, e), Laws.Pw(Nat.add(d, e), p)) : Nat}
      %Arith.add_assoc_sym(Nat.mul(e, Laws.Pw(Nat.add(d, e), p)), Nat.mul(d, Nat.mul(e, Laws.Geo(d, e, p))), Nat.mul(d, Laws.Pw(d, p))) : {_ == Nat.mul(Nat.add(d, e), Laws.Pw(Nat.add(d, e), p)) : Nat}
      %Equal.sym(Nat, Nat.add(Nat.mul(d, Nat.mul(e, Laws.Geo(d, e, p))), Nat.mul(d, Laws.Pw(d, p))), Nat.mul(d, Nat.add(Nat.mul(e, Laws.Geo(d, e, p)), Laws.Pw(d, p))), Arith.mul_distrib_l(d, Nat.mul(e, Laws.Geo(d, e, p)), Laws.Pw(d, p))) : {Nat.add(Nat.mul(e, Laws.Pw(Nat.add(d, e), p)), _) == Nat.mul(Nat.add(d, e), Laws.Pw(Nat.add(d, e), p)) : Nat}
      %Equal.sym(Nat, Nat.add(Nat.mul(e, Laws.Geo(d, e, p)), Laws.Pw(d, p)), Laws.Pw(Nat.add(d, e), p), Laws.geo_sum(d, e, p)) : {Nat.add(Nat.mul(e, Laws.Pw(Nat.add(d, e), p)), Nat.mul(d, _)) == Nat.mul(Nat.add(d, e), Laws.Pw(Nat.add(d, e), p)) : Nat}
      %Arith.mul_distrib_r_sym(d, e, Laws.Pw(Nat.add(d, e), p)) : {Nat.add(Nat.mul(e, Laws.Pw(Nat.add(d, e), p)), Nat.mul(d, Laws.Pw(Nat.add(d, e), p))) == _ : Nat}
      Arith.add_comm(Nat.mul(e, Laws.Pw(Nat.add(d, e), p)), Nat.mul(d, Laws.Pw(Nat.add(d, e), p)))

# floor_fires_forever: two periods from empty fire once and return to empty.
def Laws.floor_fires_forever(n):
  match n:
    case 0n:
      {==}
    case 1n+p:
      %Laws.floor_fires_forever(p) : {1n+Laws.Fires(Laws.Dbl(p), 0n) == 1n+_ : Nat}
      {==}

def main() -> Nat:
  Laws.Fires(Laws.Dbl(5n), 0n)
