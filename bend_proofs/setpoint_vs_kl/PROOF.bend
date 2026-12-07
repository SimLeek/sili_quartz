import ./LAWS.bend as Laws
import Base

# All laws are closed computations: both sides reduce to the same numeral.
def Laws.sp_sep_m0():
  {==}

def Laws.sp_sep_m2():
  {==}

def Laws.sp_sep_m4():
  {==}

def Laws.sp_sep_m6():
  {==}

def Laws.sp_partial_m0():
  {==}

def Laws.sp_partial_m6():
  {==}

def Laws.sp_clip_s0():
  {==}

def Laws.sp_clip_s1():
  {==}

def Laws.unit_q_half_prefers_dup():
  {==}

def Laws.unit_q_three_quarters_prefers_sep():
  {==}

def Laws.kl_two_thirds_three():
  {==}

def Laws.kl_two_thirds_three_den():
  {==}

def Laws.kl_zero_three():
  {==}

def Laws.kl_zero_three_den():
  {==}

def Laws.kl_crossover_bracket():
  {==}

def main() -> Nat:
  Laws.Sv.sp(8n, 0n, 2n)
