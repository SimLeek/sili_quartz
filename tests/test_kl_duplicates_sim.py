"""The proven property of energy's KL priors (docs/results/2026-12-06-kl-duplicates-sim.md), pinned:
the sim imports energy.py's KL functions, so changing them changes this result."""

import importlib.util
from pathlib import Path

import pytest


def _sim():
    path = Path(__file__).resolve().parents[1] / "tools" / "sims" / "kl_duplicates.py"
    spec = importlib.util.spec_from_file_location("kl_duplicates", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("arm,energy", [("both", {}), ("energy", {}),
                                        ("energy", {"reactivity": 0.0256, "setpoint": 0.25})])
def test_priors_make_planted_duplicates_die_out(arm, energy):
    # the last case: both KLs and the setpoint error together (user, 2026-12-07)
    m = _sim()
    rows = [m.run(arm, seed, 1500, [1500], w_kl=0.05, noise=0.05, **energy)[-1] for seed in range(3)]
    assert sum(r["planted_alive"] for r in rows) / 3 <= 0.1
    assert min(r["recovered"] for r in rows) >= (12 if arm == "both" or energy else 8)


def test_without_a_prior_duplicates_survive():
    m = _sim()
    rows = [m.run("none", seed, 1500, [1500], w_kl=0.05, noise=0.05)[-1] for seed in range(3)]
    assert sum(r["planted_alive"] for r in rows) / 3 >= 0.25


def test_reactivity_per_token_means_the_same_at_any_window():
    # reactivity is per token (a mean over the call's tokens): the same 0.0256 is good at T = 64 and
    # T = 256, and 2.0 at T = 64 collapses the code (the old summed rule, r x T, now built in)
    m = _sim()
    for batch in (64, 256):
        rows = [m.run("energy", s, 1500, [1500], w_kl=0.05, noise=0.05, reactivity=0.0256, setpoint=0.25, batch=batch)[-1]
                for s in range(3)]
        assert sum(x["planted_alive"] for x in rows) / 3 <= 0.1 and min(x["recovered"] for x in rows) >= 12, (batch, rows)
    rows = [m.run("energy", s, 1500, [1500], w_kl=0.05, noise=0.05, reactivity=2.0, setpoint=0.25, batch=64)[-1]
            for s in range(3)]
    assert max(x["recovered"] for x in rows) <= 6 and min(x["recon"] for x in rows) > 0.02, rows
