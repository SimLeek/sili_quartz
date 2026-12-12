import importlib.util
import sys
from pathlib import Path

import numpy as np


def _probe():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools" / "probes"))
    spec = importlib.util.spec_from_file_location("concept_direction", root / "tools" / "probes" / "concept_direction.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_set_ranges_and_files(tmp_path):
    m = _probe()
    assert m.parse_set("dialog:5-7,3,7") == ("dialog", [3, 5, 6, 7])
    f = tmp_path / "s.txt"
    f.write_text("10\n12-13\n")
    assert m.parse_set(f"menu:@{f}") == ("menu", [10, 12, 13])


def test_direction_and_loo_find_a_planted_concept():
    m = _probe()
    rng = np.random.default_rng(0)
    axis = np.zeros(64)
    axis[5] = 1.0
    pos = rng.normal(size=(12, 64)) + 6.0 * axis  # above the mean-difference noise, ~sqrt(2*64/12)
    neg = rng.normal(size=(12, 64))
    d = m.direction(pos, neg)
    assert abs(np.linalg.norm(d) - 1) < 1e-9 and d[5] > 0.6
    assert m.loo_accuracy(pos, neg) > 0.9
    assert m.loo_accuracy(rng.normal(size=(12, 64)), rng.normal(size=(12, 64))) < 0.8  # no concept: near chance


def test_analyse_separates_frames_along_the_concept_and_beats_the_null():
    m = _probe()
    rng = np.random.default_rng(1)
    dim, layers = 48, 2
    axis = np.zeros(dim)
    axis[3] = 1.0

    def bank(n, shift):
        x = rng.normal(size=(n, layers, dim))
        x[:, 1] += shift * axis  # the concept exists at block 2 only
        return x

    text = {c: {r: bank(12, s) for r in m.READS} for c, s in (("a", 6.0), ("b", 0.0), ("n", 0.0))}
    frames = {"dialog": {r: bank(30, 2.0) for r in m.READS}, "other": {r: bank(30, 0.0) for r in m.READS}}
    out = m.analyse(text, frames, [["a", "b"]], [("dialog", "other")], [0, 1], k_null=50)
    hit = out["mean"][2]["a-b"]
    assert hit["text_acc"] > 0.9 and hit["contrasts"]["dialog-other"]["d"] > 1.0
    assert hit["contrasts"]["dialog-other"]["null_pct"] > 0.9
    miss = out["mean"][1]["a-b"]["contrasts"]["dialog-other"]
    assert abs(miss["d"]) < 1.0


def test_cohens_d_sign_and_scale():
    m = _probe()
    assert m.cohens_d(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == 0.0
    assert m.cohens_d(np.array([2.0, 3.0, 4.0]), np.array([0.0, 1.0, 2.0])) > 1.5
