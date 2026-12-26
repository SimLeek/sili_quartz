"""tools/journal: the table reader, and every sili_quartz-only journal entry builds from the write-ups."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("plotly")
pytest.importorskip("markdown_it")
pytest.importorskip("jinja2")

JOURNAL = Path(__file__).resolve().parents[1] / "tools" / "journal"
sys.path.insert(0, str(JOURNAL))

import build  # noqa: E402
import entries  # noqa: E402
from charts import number, numbers  # noqa: E402
from tables import read_tables  # noqa: E402


def test_table_reader_keeps_headings_and_cells():
    text = "# A\n\n| x | y |\n|---|---|\n| 1 | **2.5%** |\n\n## B\n\n| z |\n|---|\n| 3 |\n"
    first, second = read_tables(text=text)
    assert (first.heading, first.header, first.rows) == ("A", ["x", "y"], [["1", "**2.5%**"]])
    assert first.column("y") == ["**2.5%**"]
    assert second.heading == "B" and second.rows == [["3"]]


def test_cell_numbers():
    assert numbers("16.9 ± 3.1") == [16.9, 3.1]
    assert numbers("3.58→3.70") == [3.58, 3.70]
    assert number(".75") == 0.75
    assert number("1,529.1") == 1529.1
    assert number("–") is None
    assert number("92 ms, 45 MiB", 1) == 45


def test_every_quartz_entry_builds():
    """Entries that read only sili_quartz's own write-ups must build (no network, no run data)."""
    context = build.Context(repos_dir=None, craftax_runs=None)
    failures = []
    for item in entries.ENTRIES:
        if any(repo != entries.QUARTZ for _, repo, _ in item.sources):
            continue
        try:
            item.build(context)
        except Exception as error:  # report every broken entry at once
            failures.append(f"{item.id}: {type(error).__name__}: {error}")
    assert not failures, "\n".join(failures)
