import importlib.util
from pathlib import Path


def _bench():
    path = Path(__file__).resolve().parents[1] / "tools" / "probes" / "kv_bench.py"
    spec = importlib.util.spec_from_file_location("kv_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fit_recovers_planted_copies_and_intercept():
    m = _bench()
    per = 12288
    rows = [{"gpu": "g", "max_len": n, "per_token": per, "peak_reserved": 2 * 2**30 + 2.5 * per * n,
             "peak_allocated": 2**30 + 2.0 * per * n, "reaction_s": 0.4} for n in (8192, 16384, 32768)]
    res = m.fit(rows)
    r = next(x for x in res if x.get("memory") == "peak_reserved")
    assert r["copies"] == 2.5 and abs(r["intercept_gib"] - 2.0) < 1e-3
    a = next(x for x in res if x.get("memory") == "peak_allocated")
    assert a["copies"] == 2.0
