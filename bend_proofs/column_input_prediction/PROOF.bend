import ./LAWS.bend as Laws
import ../lib/NAT.bend as Arith
import Base

def Laws.own_target_collapses(c):
  match c:
    case 0n:
      {==}
    case 1n+p:
      Laws.own_target_collapses(p)

# c = 0 .. 7 by computation; c = 8 + q: (5 + q) + (1 + q) >= 4.
def Laws.raw_target_pays_change(c):
  match c:
    case 0n:
      {==}
    case 1n+c1:
      match c1:
        case 0n:
          {==}
        case 1n+c2:
          match c2:
            case 0n:
              {==}
            case 1n+c3:
              match c3:
                case 0n:
                  {==}
                case 1n+c4:
                  match c4:
                    case 0n:
                      {==}
                    case 1n+c5:
                      match c5:
                        case 0n:
                          {==}
                        case 1n+c6:
                          match c6:
                            case 0n:
                              {==}
                            case 1n+c7:
                              match c7:
                                case 0n:
                                  {==}
                                case 1n+q:
                                  {==}

def Laws.single_neuron_pinned():
  {==}

def Laws.pair_has_free_direction():
  {==}

def Laws.split_move_free(a, b, k, t):
  %Arith.add_assoc(a, k, b) : {Laws.Cp.sq(Laws.Cp.dist(Nat.add(Nat.add(a, k), b), Nat.mul(2n, t))) == Laws.Cp.sq(Laws.Cp.dist(_, Nat.mul(2n, t))) : Nat}
  {==}

def Laws.offset_small_beta():
  {==}

def Laws.offset_equal_weights():
  {==}

def Laws.cost_quadratic_in_beta():
  {==}

def Laws.uniform_weight_on_still():
  {==}

def Laws.change_weight_on_change():
  {==}

def Laws.pooled_target_consistent(a, b, c, d):
  Arith.add_middle_swap(a, b, c, d)

def main() -> Nat:
  Laws.Cp.zeros2(6n, 6n, 3n)
