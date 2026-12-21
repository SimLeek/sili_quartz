import importlib.util
import sys
from pathlib import Path


def _report():
    path = Path(__file__).resolve().parents[1] / "tools" / "report.py"
    spec = importlib.util.spec_from_file_location("report", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["report"] = mod  # dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def test_noise_floor_pools_repeats_and_marks_beat_it():
    m = _report()
    assert m.group_of("B1c_n3") == "B1c" and m.group_of("B1c") == "B1c"
    table = {"B1c": {"coverage": 1.0, "energy last": 0.9}, "B1c_n2": {"coverage": 1.2, "energy last": 0.9},
             "R2": {"coverage": 2.0, "energy last": 0.5}, "R4": {"coverage": 0.1, "energy last": 0.9}}
    for row in table.values():
        for c, _, _ in m.COLUMNS:
            row.setdefault(c, None)
    floors = m.noise_floors(table)
    assert abs(floors["coverage"] - (0.02 ** 0.5)) < 1e-9      # one repeat pair: var of (1.0, 1.2)
    assert "energy last" not in floors or floors["energy last"] == 0.0
    mk = m.marks(table, floors)
    assert mk[("R2", "coverage")] == "u"                          # beats the best other (1.2) by > 0.14
    assert mk[("B1c_n2", "coverage")] == "i"                      # beats the worst (0.1), not the best
    assert ("R4", "coverage") not in mk
    assert ("R2", "effective scenes") not in mk                   # ~ columns are never marked


def test_time_left_formatting_flags_weeks():
    m = _report()
    assert m.fmt_dur(59) == "0m59s" and m.fmt_dur(3700) == "1h01m"
    assert "narrow" in m.fmt_dur(86400 * 8)
