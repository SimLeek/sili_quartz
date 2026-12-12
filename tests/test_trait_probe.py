import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _probe():
    sys.path.insert(0, str(ROOT / "tools" / "probes"))
    spec = importlib.util.spec_from_file_location("trait_probe", ROOT / "tools" / "probes" / "trait_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_item_file_is_the_full_ipip_hexaco():
    items = json.loads((ROOT / "tools" / "probes" / "concepts" / "ipip_hexaco.json").read_text())["items"]
    assert len(items) == 240
    facets = {}
    for it in items:
        facets[it["facet"]] = facets.get(it["facet"], 0) + 1
        assert it["key"] in "+-" and it["domain"] == it["facet"][0] and it["text"].endswith((".", '."'))
    assert len(facets) == 24 and set(facets.values()) == {10}


def test_first_person_and_likert():
    m = _probe()
    assert m.first_person("Keep things tidy.") == "I keep things tidy."
    assert m.first_person("Am not bothered by disorder.") == "I am not bothered by disorder."
    s, mass = m.likert(np.array([0, 0, 0, 0, 2.0]), 0.5)
    assert s == 5.0 and mass == 0.5
    assert abs(m.likert(np.ones(5), 1.0)[0] - 3.0) < 1e-9


def test_keyed_scores_cancel_acquiescence():
    m = _probe()
    items = [{"facet": f"{d}:x", "domain": d, "key": k, "text": "t."} for d in "HO" for k in "++--"]
    yes = np.full(len(items), 5.0)  # agrees with everything
    out = m.trait_scores(items, yes, lambda v: 6.0 - v)
    assert out["acquiescence"] == 5.0
    assert out["domains"]["H"]["keyed"] == 3.0  # + items 5, - items flipped to 1: a neutral trait
    trait = np.array([5, 5, 1, 1, 1, 1, 5, 5], float)  # high H, low O, consistent across keyings
    out = m.trait_scores(items, trait, lambda v: 6.0 - v)
    assert out["domains"]["H"]["keyed"] == 5.0 and out["domains"]["O"]["keyed"] == 1.0


def test_agreement_scale_maps_true_and_false_to_plus_minus_one():
    m = _probe()
    mid, half = m.agreement_scale(np.array([3.0, 5.0]), np.array([-1.0, 1.0]))
    assert (4.0 - mid) / half == 1.0 and (0.0 - mid) / half == -1.0
