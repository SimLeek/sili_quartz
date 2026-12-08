import importlib.util
from pathlib import Path

import numpy as np


def _probe():
    path = Path(__file__).resolve().parents[1] / "tools" / "probes" / "agency_probe.py"
    spec = importlib.util.spec_from_file_location("agency_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


NOOP = "<|action_start|>0 0 0 ; ; ; ; ; ; <|action_end|>"


def test_classify_actions():
    m = _probe()
    assert m.classify("<|action_start|>40 -10 0 ; ; ; ; ; ; <|action_end|>", NOOP) == "camera"
    assert m.classify("<|action_start|>2 0 0 ; W ; W ; W ; W ; ; <|action_end|>", NOOP) == "walk"
    assert m.classify("<|action_start|>0 4 0 ; LB ; LB ; LB ; ; ; <|action_end|>", NOOP) == "act"
    assert m.classify(NOOP, NOOP) == "quiet"
    # a no-op right after walking is not quiet: its own movement may still be playing out
    assert m.classify(NOOP, "<|action_start|>0 0 0 ; W ; W ; ; ; ; <|action_end|>") is None
    assert m.classify(NOOP, None) is None
    assert m.classify("<|action_start|>40 0 0 ; W ; W ; W ; ; ; <|action_end|>", NOOP) is None  # mixed


def test_split_quiet_percentiles():
    m = _probe()
    lo, hi = m.split_quiet(list(range(100)))
    assert abs(lo - 29.7) < 1e-6 and abs(hi - 84.15) < 1e-6


def test_reliance_zero_when_the_text_is_ignored_and_one_when_it_decides():
    m = _probe()
    rng = np.random.default_rng(0)
    a = rng.normal(size=(30, 8)) + np.r_[3.0, np.zeros(7)]
    b = rng.normal(size=(30, 8))
    assert abs(m.reliance(a, b, a, b)) < 1e-9          # swapping changed nothing
    assert abs(m.reliance(a, b, b, a) - 1.0) < 1e-9    # each class took the other's states
