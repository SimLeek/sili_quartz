"""Read the tables out of the results write-ups (docs/results/*.md and friends).

Each table comes back with the heading it sits under, so the journal spec can
name a table by its doc and heading instead of by position.
"""

from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt

PARSER = MarkdownIt("commonmark").enable("table")


@dataclass
class Table:
    heading: str
    header: list
    rows: list = field(default_factory=list)

    def column(self, name):
        """Cells of one column, found by exact header text or by prefix."""
        index = self.column_index(name)
        return [row[index] if index < len(row) else "" for row in self.rows]

    def column_index(self, name):
        for index, title in enumerate(self.header):
            if title == name:
                return index
        for index, title in enumerate(self.header):
            if title.startswith(name):
                return index
        raise KeyError(f"no column {name!r} in table under {self.heading!r}: {self.header}")

    def row(self, label):
        """The row whose first cell is `label` (exact, then prefix)."""
        for row in self.rows:
            if row and row[0] == label:
                return row
        for row in self.rows:
            if row and row[0].startswith(label):
                return row
        raise KeyError(f"no row {label!r} in table under {self.heading!r}")


def read_tables(path=None, text=None):
    """All tables in one markdown file (or text), in order, each with its nearest heading."""
    if text is None:
        text = Path(path).read_text(encoding="utf-8")
    tokens = PARSER.parse(text)
    tables = []
    heading = ""
    current = None
    in_head = False
    row = None
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            heading = tokens[index + 1].content.strip()
        elif token.type == "table_open":
            current = Table(heading=heading, header=[])
        elif token.type == "thead_open":
            in_head = True
        elif token.type == "thead_close":
            in_head = False
        elif token.type == "tr_open":
            row = []
        elif token.type in ("th_open", "td_open"):
            row.append(tokens[index + 1].content.strip())
        elif token.type == "tr_close":
            if in_head:
                current.header = row
            else:
                current.rows.append(row)
        elif token.type == "table_close":
            tables.append(current)
            current = None
    return tables


def find_table(path, heading=None, first_column=None, index=0):
    """The `index`-th table whose heading starts with `heading` and/or whose
    first header cell starts with `first_column`."""
    matches = [
        table
        for table in read_tables(path)
        if (heading is None or table.heading.startswith(heading))
        and (first_column is None or (table.header and table.header[0].startswith(first_column)))
    ]
    if len(matches) <= index:
        raise KeyError(
            f"no table #{index} with heading {heading!r} / first column {first_column!r} in {path}"
        )
    return matches[index]
