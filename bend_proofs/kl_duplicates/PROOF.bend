import ./LAWS.bend as Laws
import Base

# All laws are closed computations: both sides reduce to the same numeral.
def Laws.kl_half_two():
  {==}

def Laws.kl_one_two():
  {==}

def Laws.kl_zero_two():
  {==}

def Laws.kl_three_quarters():
  {==}

def Laws.kl_at_target():
  {==}

def Laws.case1_unit_P():
  {==}

def Laws.case1_unit_Q_equal():
  {==}

def Laws.case1_pop_P():
  {==}

def Laws.case1_pop_gap():
  {==}

def Laws.case2_unit_P():
  {==}

def Laws.case2_unit_gap():
  {==}

def main() -> Nat:
  Laws.Kl.num(3n, 4n)
