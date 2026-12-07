import ./LAWS.bend as Laws
import Base

# All laws are closed computations: both sides reduce to the same numeral.
def Laws.dup_doubles_entry():
  {==}

def Laws.dup_doubles_diagonal():
  {==}

def Laws.dup_keeps_pr():
  {==}

def Laws.pixels_A_side():
  {==}

def Laws.pixels_B_side():
  {==}

def Laws.features_A_side():
  {==}

def Laws.features_B_side():
  {==}

def main() -> Nat:
  Laws.Div.cross(2n, 4n, 1n, 1n, 2n)
