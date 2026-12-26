# Research journal

[index.html](index.html): the energy-curiosity RL work as a results-first page. One card per experiment
or milestone: date, a one-line result, the charts, and a link to the full write-up. Charts are
interactive (hover, zoom; the merged-token chart rotates in 3D).

Open `index.html` in a browser (charts load plotly.js from its CDN, so they need a connection).

## Refresh it

The charts are drawn from the tables in `docs/results/*.md`, so after a write-up lands:

```bash
pip install -e ".[journal]"
python tools/journal/build.py --repos ~/src            # folder with sili_peridot etc.; else fetched from GitHub
python tools/journal/build.py --craftax-runs ~/results_data/craftax/abl   # adds the Craftax learning curves
```

- A write-up with no card yet is listed under its chapter's "Also in this stretch".
- To give one a card, add an `@entry` in `tools/journal/entries.py` (date, title, one-line result,
  a build function that reads the doc's table).
- A chart that fails to build shows in the red bar at the top of the page; the build also exits 1.
- "Raw data not on GitHub" lists every run folder the write-ups name on your machines.
