"""Build the visual research journal: docs/journal/index.html.

    python tools/journal/build.py [--repos DIR] [--craftax-runs DIR] [--out docs/journal/index.html]

Charts are drawn from the tables in docs/results/*.md (and the other repos' docs),
so rerun this after a write-up lands. --repos is the folder holding clones of the
other repos (sili_peridot, ...); without one, their files are fetched from GitHub.
--craftax-runs is a folder of Craftax run dirs (NAME_sSEED/log.jsonl) for the
learning curves. A chart that fails to build shows up in the page's red bar.

Needs: pip install -e ".[journal]"  (plotly, markdown-it-py, jinja2)
"""

import argparse
import base64
import datetime
import re
import sys
import traceback
import urllib.request
from pathlib import Path

import jinja2
import plotly.offline

HERE = Path(__file__).resolve().parent
QUARTZ_DIR = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(QUARTZ_DIR / "tools"))

import entries as journal  # noqa: E402

RAW_PATH = re.compile(r"`(~/[^`\s]+)`|\b(runs/[\w./*{}-]+)")


class Context:
    def __init__(self, repos_dir, craftax_runs):
        self.quartz_dir = QUARTZ_DIR
        self.repos_dir = repos_dir
        self.craftax_runs = craftax_runs
        self.covered = set()
        self.gaps = {}

    def quartz(self, path):
        return QUARTZ_DIR / path

    def link(self, repo, path):
        return f"https://github.com/{repo}/blob/main/{path}"

    def read_other_bytes(self, repo, path):
        """A file from another repo: a local clone under --repos first, then GitHub."""
        name = repo.split("/")[1]
        if self.repos_dir:
            for folder in self.repos_dir.iterdir():
                if folder.name.lower() == name.lower() and (folder / path).exists():
                    return (folder / path).read_bytes()
        url = f"https://raw.githubusercontent.com/{repo}/main/{path}"
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read()

    def read_other(self, repo, path):
        return self.read_other_bytes(repo, path).decode("utf-8")

    def image_uri(self, repo, path):
        """An image from another repo, inlined so the page works offline and as an artifact."""
        data = base64.b64encode(self.read_other_bytes(repo, path)).decode("ascii")
        return f"data:image/png;base64,{data}"

    def gap(self, entry_id, text):
        self.gaps.setdefault(entry_id, []).append(text)


def raw_paths(path):
    """Paths the write-up names as data kept off GitHub (~/... on a machine, or ignored runs/)."""
    found = []
    for match in RAW_PATH.finditer(path.read_text(encoding="utf-8")):
        value = (match.group(1) or match.group(2)).rstrip(".,;:)")
        if value.endswith((".py", ".sh", ".log")):  # scripts and logs, not result data
            continue
        if value not in found:
            found.append(value)
    return found


def chapter_for(date):
    key = journal.CHAPTER_BY_DATE[0][1]
    for start, chapter in journal.CHAPTER_BY_DATE:
        if date >= start:
            key = chapter
    return key


def build(out, repos_dir, craftax_runs):
    context = Context(repos_dir, craftax_runs)
    errors, figures, chapters = [], [], {key: [] for key, _, _ in journal.CHAPTERS}
    for item in journal.ENTRIES:
        blocks = []
        try:
            for index, block in enumerate(item.build(context) or []):
                if isinstance(block, dict):
                    blocks.append({"html": block["html"]})
                else:
                    block_id = f"figure-{item.id}-{index}"
                    figures.append((block_id, block.to_json()))
                    blocks.append({"figure": block_id})
        except Exception as error:  # one broken chart must not take the page down
            last = traceback.extract_tb(error.__traceback__)[-1]
            errors.append(
                {
                    "where": item.title,
                    "message": f"{type(error).__name__}: {error} ({Path(last.filename).name}:{last.lineno})",
                }
            )
        context.covered.update(item.docs)
        raw = []
        for doc in item.docs:
            path = QUARTZ_DIR / doc
            if path.exists():
                raw += [p for p in raw_paths(path) if p not in raw]
            else:
                errors.append({"where": item.title, "message": f"write-up not found: {doc}"})
        chapters[item.chapter].append(
            {
                "id": item.id,
                "date": item.date,
                "title": item.title,
                "takeaway": item.takeaway,
                "blocks": blocks,
                "gaps": context.gaps.get(item.id, []),
                "raw": raw,
                "sources": [(label, context.link(repo, path)) for label, repo, path in item.sources],
            }
        )

    docs = sorted((QUARTZ_DIR / "docs/results").glob("20*.md"))
    also = {key: [] for key in chapters}
    raw_index = {}
    for path in docs:
        relative = str(path.relative_to(QUARTZ_DIR))
        for raw in raw_paths(path):
            raw_index.setdefault(raw, []).append(path.stem[:10])
        if relative in context.covered:
            continue
        title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ").strip()
        title = re.sub(r"\s*\(?2026-\d\d-\d\d[^)]*\)?$", "", title)
        date = path.name[:10]
        also[chapter_for(date)].append((date, title, context.link(journal.QUARTZ, relative)))

    page = jinja2.Environment(loader=jinja2.FileSystemLoader(HERE), autoescape=True).get_template(
        "template.html"
    )
    html = page.render(
        errors=errors,
        figures=figures,
        chapters=[
            {
                "key": key,
                "title": title,
                "range": span,
                "entries": sorted(chapters[key], key=lambda e: e["date"]),
                "also": also[key],
            }
            for key, title, span in journal.CHAPTERS
        ],
        decisions=[
            (date, text, f"https://github.com/{journal.QUARTZ}/blob/main/{link}")
            for date, text, link in journal.DECISIONS
        ],
        raw_index=sorted((path, sorted(set(dates))) for path, dates in raw_index.items()),
        entry_count=len(journal.ENTRIES),
        doc_count=len(docs),
        built=datetime.date.today().isoformat(),
        plotly_url=f"https://cdn.plot.ly/plotly-{plotly.offline.get_plotlyjs_version()}.min.js",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return errors


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=QUARTZ_DIR / "docs/journal/index.html")
    parser.add_argument("--repos", type=Path, default=None, help="folder with clones of the other repos")
    parser.add_argument("--craftax-runs", type=Path, default=None, help="folder of Craftax run dirs")
    args = parser.parse_args()
    errors = build(args.out, args.repos, args.craftax_runs)
    print(f"wrote {args.out}" + (f" with {len(errors)} error(s):" if errors else ""))
    for error in errors:
        print(f"  {error['where']}: {error['message']}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
