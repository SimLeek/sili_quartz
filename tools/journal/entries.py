"""The journal's entries: one per experiment or milestone, results first.

Each entry names its source write-up and builds its charts from that write-up's
tables, so the page follows the docs when they change. Text here is one line
per entry; the write-up linked under it holds the rest.

An entry's build(context) returns a list of plotly figures and/or {"html": ...}
blocks. If it raises, the page shows the error in the red bar and keeps going.
"""

import re
from dataclasses import dataclass, field

import plotly.graph_objects as go
from charts import (
    AXIS,
    BLUE_RAMP,
    CRITICAL,
    GRAY,
    INK_2,
    SERIES,
    bars,
    layout,
    line,
    number,
    numbers,
    reference_line,
)
from tables import find_table, read_tables

QUARTZ = "SimLeek/sili_quartz"


@dataclass
class Entry:
    id: str
    date: str
    chapter: str
    title: str
    takeaway: str
    sources: list
    build: object = None
    docs: list = field(default_factory=list)


ENTRIES = []


def entry(id, date, chapter, title, takeaway, sources, docs=()):
    """sources: (label, repo, path) triples. docs: sili_quartz write-ups this entry covers
    (sources in sili_quartz are added automatically)."""

    def wrap(build):
        covered = list(docs) + [path for _, repo, path in sources if repo == QUARTZ]
        ENTRIES.append(Entry(id, date, chapter, title, takeaway, list(sources), build, covered))
        return build

    return wrap


def q(path):
    return ("write-up", QUARTZ, path)


CHAPTERS = [
    ("groundwork", "Groundwork in the other repos", "2025-10 to 2026-11"),
    ("memory", "Memory past the attention window", "2026-11-15 to 11-17"),
    ("collapse", "Energy against loops and model collapse", "2026-11-22 to 11-23"),
    ("minecraft", "Minecraft: first agents and the predictor", "2026-11-26 to 12-05"),
    ("health", "Neuron health: duplicates, dead units, menus", "2026-12-06 to 12-13"),
    ("traps", "Traps and actor energy", "2026-12-15 to 12-20"),
    ("small", "Small models: vision encoder and Craftax", "2026-12-20 to 12-25"),
]

# Which chapter an un-charted write-up falls in, by its date (YYYY-MM-DD prefix).
CHAPTER_BY_DATE = [
    ("2026-11-15", "memory"),
    ("2026-11-20", "collapse"),
    ("2026-11-26", "minecraft"),
    ("2026-12-06", "health"),
    ("2026-12-14", "traps"),
    ("2026-12-20", "small"),
]

DECISIONS = [
    ("2026-11-17", "Omega window kept; poly2 keys dropped (fail at scale)", "docs/JOURNAL.md"),
    (
        "2026-12-06",
        "Column predictor of the next input is required; setpoint energy reward kept over bucket",
        "docs/energy-controller/3-results.md",
    ),
    (
        "2026-12-18",
        "Actor energy stays on (per-neuron setpoints alone loop for 5-11 min)",
        "docs/results/2026-12-18-energy-setup-study.md",
    ),
    (
        "2026-12-20",
        "Actor: floor + frustration + effect reward, plain divisor (EFX_ctl)",
        "docs/results/2026-12-20-energy-actor-combos.md",
    ),
    (
        "2026-12-21",
        "Encoder loss: uniform squared error + input member",
        "docs/results/2026-12-21-column-encoder.md",
    ),
    (
        "2026-12-22",
        "Encoder: block columns + predictive energy, JEPA+VICReg merger",
        "docs/results/2026-12-22-merged-token-information.md",
    ),
]


# ---------------------------------------------------------------- groundwork (other repos)


@entry(
    "energywrapper",
    "2025-10-09",
    "groundwork",
    "EnergyWrapper: energy un-sticks RNNs",
    "Plain training kept a seizure-init RNN's built-in attractor and left a zero-init RNN unable to learn "
    "a copy "
    "task; the energy-wrapped RNNs stopped repeating themselves (the README suspects overfitting).",
    [("README", "SimLeek/EnergyWrapper", "README.MD")],
)
def energywrapper(context):
    pairs = [
        (
            "Seizure init, char task",
            "rnn_error_plot_seizure_char_control.png",
            "rnn_error_plot_seizure_char_wrapped.png",
        ),
        (
            "Zero init, copy task",
            "rnn_error_plot_zero_copy_control.png",
            "rnn_error_plot_zero_copy_wrapped.png",
        ),
    ]
    rows = []
    for label, plain, wrapped in pairs:
        images = [context.image_uri("SimLeek/EnergyWrapper", "plots/" + name) for name in (plain, wrapped)]
        rows.append(
            f'<div class="pair"><div class="pair-label">{label}</div>'
            f'<figure><img src="{images[0]}" alt="{label}, plain"><figcaption>plain</figcaption></figure>'
            f'<figure><img src="{images[1]}" alt="{label}, energy wrapped">'
            f"<figcaption>energy wrapped</figcaption></figure></div>"
        )
    return [
        {
            "html": '<p class="note">Error per position, lower is better (plots from the repo).</p>'
            + "".join(rows)
        }
    ]


@entry(
    "robonet",
    "2026-07-13",
    "groundwork",
    "robot_network: the agent's hands and eyes",
    "Remote desktop with a shared-memory AI bridge; every Minecraft run in sili_quartz plays through it.",
    [("README", "SimLeek/robot_network", "README.md")],
)
def robonet(context):
    milestones = [
        ("2026-07-16", "", "AI desktop control, audio both ways, key-hold watchdog"),
        ("2026-07-23", "#4", "Shared-memory AI bridge (video, audio, text selection)"),
        ("2026-11-25", "#5", "AI over localhost: headless brain, key blocklist, kill switch"),
        ("2026-12-01", "#6", "Relative mouse moves"),
        ("2026-12-13", "#8", "Video latency: wake on frames, no event-loop spin"),
        ("2026-12-15", "#9", "AI heartbeat is a watchdog only"),
    ]
    return [{"html": milestone_list(milestones, "SimLeek/robot_network")}]


@entry(
    "sili-engine",
    "2026-07-25",
    "groundwork",
    "sili__new: the sparse CPU engine",
    "Sparse layers (DISLDO/SISLDO) with importance as the optimizer, FP4/FP8 weights, block4 SIMD tiles, "
    "and EnergyDynamics; Bend proofs for FP4 trainability and noise-selected credit.",
    [
        ("README", "SimLeek/sili__new", "README.md"),
        ("energy proofs", "SimLeek/sili__new", "energy-proofs.md"),
    ],
)
def sili_engine(context):
    milestones = [
        ("2026-07-27", "#20", "FP4 stochastic rounding"),
        ("2026-07-30", "#23", "Sparse linear layer on dual block4 tiles"),
        ("2026-08-04", "#31", "RMSprop-style importance"),
        ("2026-08-05", "#32/#33", "FP8 DISLDO"),
        ("2026-09-10", "#50/#51", "AVX2 block4 widening, codec refactor"),
        ("2026-11-14", "#56", "dy sparsity schedule"),
        ("2026-11-22", "#57-#59", "Bend proofs: noise-selected credit, FP4 trainability"),
    ]
    return [{"html": milestone_list(milestones, "SimLeek/sili__new")}]


@entry(
    "mqar",
    "2026-09-18",
    "groundwork",
    "sili_peridot: sparse recurrent recall (MQAR)",
    "Dense width 288 at lr 0.01 reached vocab 126, k=3 in 13,601 steps. On 2026-10-04 the "
    "freeze-gated sleep recipe reached k=7, past the in-context limit (k=5).",
    [
        ("leaderboard", "SimLeek/sili_peridot", "MQAR_LEADERBOARD.md"),
        ("journal", "SimLeek/sili_peridot", "JOURNAL.md"),
    ],
)
def mqar(context):
    text = context.read_other("SimLeek/sili_peridot", "MQAR_LEADERBOARD.md")
    table = [t for t in read_tables(text=text) if t.header and t.header[0] == "Date"][0]
    names, steps, colors, hover = [], [], [], []
    skipped = 0
    for row in table.rows:
        reached = row[table.column_index("Milestone")].replace("**", "")
        steps_cell = row[table.column_index("Steps")].replace("**", "").strip()
        if not steps_cell[:1].isdigit():
            skipped += 1  # never reached a logged milestone, or still running
            continue
        run_steps = number(steps_cell)
        raw_mechanism = row[table.column_index("Mechanism")].replace("**", "")
        density = re.search(r"~[\d.]+% density", raw_mechanism)
        mechanism = re.sub(r"\s*\([^)]*\)|,\s*peak_lr.*$", "", raw_mechanism)
        mechanism += f" {density.group(0)}" if density else ""
        width = number(row[table.column_index("state_width")])
        lr = row[table.column_index("peak_lr")].replace("**", "")
        label = f"{short(mechanism, 48)} · w{width:.0f} · lr {lr}"
        full = "vocab=126, k=3" in reached and "stuck" not in reached
        names.append(label)
        steps.append(run_steps)
        colors.append(SERIES[0] if full else GRAY)
        hover.append(f"{label}<br>{reached}<br>{run_steps:,.0f} steps")
    order = sorted(range(len(steps)), key=lambda i: (colors[i] != SERIES[0], steps[i]))
    figure = go.Figure(
        bars(
            [names[i] for i in order],
            [steps[i] for i in order],
            [colors[i] for i in order],
            horizontal=True,
            hover=[hover[i] for i in order],
        )
    )
    figure.update_yaxes(autorange="reversed")
    layout(
        figure,
        f"Steps to the level each run reached (blue: vocab 126 + k=3; gray: stuck lower; "
        f"{skipped} runs with no logged step left out)",
        "steps",
        None,
        height=520,
        legend=False,
    )
    return [figure]


# ---------------------------------------------------------------- memory


@entry(
    "long-runs",
    "2026-11-15",
    "memory",
    "Titans vs combined (Titans + RMT tokens), long runs",
    "Both solve the task by ~2k steps; combined leads on the 32-pair probe and wobbles less.",
    [q("docs/results/2026-11-15-long-family-runs.md")],
)
def long_runs(context):
    table = find_table(context.quartz("docs/results/2026-11-15-long-family-runs.md"), first_column="step")
    step = [number(c) for c in table.column("step")]
    titans = [number(r[2]) for r in table.rows]
    combined = [number(r[4]) for r in table.rows]
    figure = go.Figure([line(step, titans, "titans", SERIES[0]), line(step, combined, "combined", SERIES[1])])
    reference_line(figure, 32, "all 32 bindings")
    return [
        layout(figure, "Bindings recovered on the 32-pair stress probe", "training step", "bindings (of 32)")
    ]


@entry(
    "omega-seeds",
    "2026-11-17",
    "memory",
    "Seven seeds: which memory trains every time",
    "Titans + omega window trains on 7/7 seeds (56.9 ± 2.0 of 64 bindings); every other arm loses a seed.",
    [q("docs/results/2026-11-17-omega-forty-k-seeds.md")],
    docs=[
        "docs/results/2026-11-17-seven-seeds-split-omega.md",
        "docs/results/2026-11-16-seeds-and-poly2-at-scale.md",
        "docs/results/2026-11-16-equal-steps-64-pair-probe.md",
    ],
)
def omega_seeds(context):
    table = find_table(
        context.quartz("docs/results/2026-11-17-omega-forty-k-seeds.md"), heading="All four arms"
    )
    arms = table.column("arm")
    trained = table.column("seeds that train")
    means = [number(c, 0) for c in table.column("30–40k mean")]
    sds = [number(c, 1) for c in table.column("30–40k mean")]
    colors = [SERIES[0] if "7/7" in t else GRAY for t in trained]
    text = [t.replace("**", "") + " seeds" for t in trained]
    figure = go.Figure(bars(arms, means, colors, errors=sds, text=text))
    figure.update_yaxes(range=[40, 64])
    return [
        layout(
            figure,
            "Bindings recovered, steps 30-40k, seeds that trained (± sd)",
            None,
            "bindings (of 64)",
            legend=False,
        )
    ]


@entry(
    "ebptt",
    "2026-11-17",
    "memory",
    "e-BPTT: credit across chunks at constant memory",
    "Per-chunk e-BPTT holds memory at 22 MiB from 28 to 1,036 tokens; full BPTT grows to 1,582 MiB. "
    "Cost: 5-10x the steps at gap 16, and 2 of 3 seeds stall at gap 64.",
    [q("docs/results/2026-11-17-ebptt-credit-sweep.md")],
)
def ebptt(context):
    table = find_table(context.quartz("docs/results/2026-11-17-ebptt-credit-sweep.md"), first_column="T")
    tokens = [number(c) for c in table.column("T")]
    figure = go.Figure()
    for index, (name, color) in enumerate(zip(table.header[1:], SERIES, strict=False)):
        memory = [number(row[index + 1], 1) for row in table.rows]
        figure.add_trace(line(tokens, memory, name, color))
    return [
        layout(
            figure, "Peak training memory vs episode length", "tokens in the episode (T)", "MiB", y_log=True
        )
    ]


# ---------------------------------------------------------------- collapse

SITE_COLORS = {"mlp": SERIES[0], "attn": SERIES[1], "resid": SERIES[2], "noise": GRAY}


@entry(
    "loops",
    "2026-11-22",
    "collapse",
    "Can energy break a repetition loop?",
    "At 1-1.5 nats of damage to real text, MLP or attention energy breaks short loops; noise needs 2-4 nats. "
    "Best pair: MLP .03 + attention .01 (3 of 3 loops, readable).",
    [q("docs/results/2026-11-22-energy-vs-loops.md")],
)
def loops(context):
    table = find_table(
        context.quartz("docs/results/2026-11-22-energy-vs-loops.md"),
        heading="Energy on attention",
        first_column="arm",
    )
    groups = {}
    for row in table.rows:
        arm = row[0].replace("**", "")
        site = arm.split()[0]
        if site not in SITE_COLORS:
            continue
        doses = [d.strip() for d in arm.split(" ", 1)[1].split("/")]
        distinct = numbers(row[1])
        damage = numbers(row[2])
        for dose, value, cost in zip(doses, distinct, damage, strict=False):
            groups.setdefault(site, []).append((cost, value, f"{site} {dose}"))
    figure = go.Figure()
    for site, points in groups.items():
        figure.add_trace(
            go.Scatter(
                x=[p[0] for p in points],
                y=[p[1] for p in points],
                mode="markers+text",
                name=site,
                text=[p[2].split()[1] for p in points],
                textposition="top center",
                textfont=dict(size=11, color=INK_2),
                marker=dict(size=11, color=SITE_COLORS[site], line=dict(color="#ffffff", width=2)),
                hovertemplate="%{hovertext}<br>damage %{x} nats<br>loop distinct-3 %{y}<extra></extra>",
                hovertext=[p[2] for p in points],
            )
        )
    reference_line(figure, 0.5, "above: loop broken")
    return [
        layout(
            figure,
            "Loop 1 after energy vs damage to real text (gibberish arms left out)",
            "extra nats on real text (damage)",
            "distinct-3 of the loop",
        )
    ]


@entry(
    "collapse",
    "2026-11-23",
    "collapse",
    "Model collapse over 10 self-trained generations",
    "MLP + attention energy stops greedy self-training's perplexity at ~78 (greedy 2,025, noise 2,294; "
    "4 seeds), but its own text loops more.",
    [q("docs/results/2026-11-23-collapse-site-sweep.md")],
    docs=["docs/results/2026-11-22-collapse-pilot.md", "docs/results/2026-11-22-model-collapse-method.md"],
)
def collapse(context):
    table = find_table(
        context.quartz("docs/results/2026-11-23-collapse-site-sweep.md"), heading="Core arms, test perplexity"
    )
    generations = [int(h[1:]) for h in table.header[1:]]
    figure = go.Figure()
    for row, color in zip(table.rows, SERIES, strict=False):
        figure.add_trace(line(generations, [number(c) for c in row[1:]], row[0], color))
    return [
        layout(
            figure,
            "Test perplexity per generation (mean of 4 seeds)",
            "generation",
            "perplexity on real text",
            y_log=True,
            height=380,
        )
    ]


# ---------------------------------------------------------------- minecraft


@entry(
    "a0",
    "2026-11-26",
    "minecraft",
    "Baselines: the untouched model vs a random policy",
    "Neither the untouched model nor its own actions replayed at random mined a log in 2 h; the model spent "
    "26 min on near-static screens, the random replay none.",
    [q("docs/results/2026-11-26-a0-esc-noxaero-baselines.md")],
    docs=[
        "docs/results/2026-11-26-a0-untouched-baseline.md",
        "docs/results/2026-11-26-a0-random-baseline.md",
    ],
)
def a0(context):
    table = find_table(
        context.quartz("docs/results/2026-11-26-a0-esc-noxaero-baselines.md"), heading="Side by side"
    )
    wanted = [
        "Mined",
        "Picked up",
        "Deaths",
        "Logs / planks / crafting tables",
        "Game time",
        "Minutes with novelty under 500",
    ]
    rows = []
    for label in wanted:
        row = table.row(label)
        rows.append((label, row[2].replace("**", ""), row[4].replace("**", "")))
    html = ['<table class="mini"><tr><th>2 h, Esc free</th><th>untouched</th><th>random</th></tr>']
    html += [f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows]
    return [{"html": "".join(html) + "</table>"}]


OUTCOME_TAGS = [
    ("collaps", "collapsed", "bad"),
    ("random", "random actions", "warn"),
    ("broke", "format broke", "bad"),
    ("oscillat", "oscillated", "warn"),
    ("ran away", "ran away", "warn"),
    ("by-product", "dark room", "bad"),
    ("got wood", "got wood", "good"),
    ("layers 1", "actions stayed sane", "good"),
]


@entry(
    "screen-stage",
    "2026-11-27",
    "minecraft",
    "Screen stage: 13 training arms, each failed its own way",
    "Mutual-information and tether objectives collapsed, went random or broke the action format within "
    "2 h; tethering only the input side (Tin3_c) kept actions sane.",
    [q("docs/energy-controller/track-a-required-pieces.md")],
)
def screen_stage(context):
    paths = sorted(context.quartz_dir.glob("docs/results/2026-11-2[67]-screen-*.md"))
    items = []
    for path in paths:
        title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
        title = re.sub(r"^Screen stage, (arm )?", "", title)
        title = re.sub(r"\s*\((stopped, )?2026-[\d-]+\)$", "", title)
        arm, _, outcome = title.partition(": ")
        tags = [(label, kind) for key, label, kind in OUTCOME_TAGS if key in outcome.lower()]
        context.covered.add(str(path.relative_to(context.quartz_dir)))
        items.append((arm, outcome, tags, path.name))
    html = ['<ul class="outcomes">']
    for arm, outcome, tags, name in items:
        tag_html = "".join(f'<span class="tag {kind}">{label}</span>' for label, kind in tags)
        html.append(
            f'<li><a href="{context.link(QUARTZ, "docs/results/" + name)}"><b>{arm}</b></a> '
            f'{tag_html}<span class="outcome">{outcome}</span></li>'
        )
    return [{"html": "".join(html) + "</ul>"}]


@entry(
    "b-line",
    "2026-12-06",
    "minecraft",
    "The predictor line: what each piece adds",
    "Without the column predictor (R4) skill is worst (-0.37) and held-out skill falls below copy; "
    "only R5 (no setpoint error) let energy get worse over the run.",
    [q("docs/energy-controller/3-results.md")],
)
def b_line(context):
    table = find_table(context.quartz("docs/energy-controller/3-results.md"), heading="3.3")
    runs = table.column("run")
    skill = [number(c) for c in table.column("skill own")]
    colors = [SERIES[0] if value >= 0 else CRITICAL for value in skill]
    figure = go.Figure(bars(runs, skill, colors, text=[f"{v:+.3f}" for v in skill]))
    reference_line(figure, 0, "copy (0)")
    scenes = [number(c) for c in table.column("effective scenes")]
    second = go.Figure(bars(runs, scenes, SERIES[0], text=[f"{v:.0f}" for v in scenes]))
    return [
        layout(
            figure,
            "Prediction skill on own play (1 - error / copy's; above 0 beats copy)",
            None,
            "skill",
            legend=False,
        ),
        layout(second, "Effective scenes visited (diversity)", None, "scenes", legend=False),
    ]


# ---------------------------------------------------------------- health


@entry(
    "menus",
    "2026-12-06",
    "health",
    "The agent prefers menus",
    "Every run spends 44-72% of frames in menus, and none habituates over 2 h.",
    [q("docs/results/2026-12-06-menu-share.md")],
)
def menus(context):
    table = find_table(context.quartz("docs/results/2026-12-06-menu-share.md"), first_column="run")
    runs = table.column("run")
    grid = [[number(v) * 10 for v in cell.split()] for cell in table.column("timeline")]
    figure = go.Figure(
        go.Heatmap(
            z=grid,
            y=runs,
            x=[f"{6 * i}-{6 * i + 6}" for i in range(len(grid[0]))],
            colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
            zmin=0,
            zmax=100,
            colorbar=dict(title=dict(text="% in menus", font=dict(color=INK_2, size=12)), ticksuffix="%"),
            xgap=2,
            ygap=2,
            hovertemplate="%{y}, minute %{x}: %{z}% in menus<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed")
    return [
        layout(
            figure,
            "Share of frames in menus over each 2 h run",
            "minute of the run",
            None,
            height=460,
            legend=False,
        )
    ]


@entry(
    "duplicates",
    "2026-12-06",
    "health",
    "KL priors kill duplicate neurons (toy SAE)",
    "Population or both KL priors leave 0-0.07 of planted duplicates alive "
    "(none: 0.38-0.59; per-unit alone: up "
    "to 0.26); both together recover the most features (11-16 of 16).",
    [q("docs/results/2026-12-06-kl-duplicates-sim.md")],
    docs=["docs/results/2026-12-07-kl-energy-arm.md", "docs/results/2026-12-08-setpoint-vs-kl.md"],
)
def duplicates(context):
    path = context.quartz("docs/results/2026-12-06-kl-duplicates-sim.md")
    figures = []
    for index, (title, axis) in enumerate(
        [
            ("Planted duplicate pairs still alive at step 3000", "share alive"),
            ("Features recovered at step 3000", "features (of 16)"),
        ]
    ):
        table = find_table(path, heading="Raw results", index=index)
        cells = table.column("KL weight")
        figure = go.Figure()
        for arm_index, (arm, color) in enumerate(zip(table.header[1:], [GRAY] + SERIES[:3], strict=False)):
            figure.add_trace(
                go.Bar(
                    x=cells,
                    y=[number(r[arm_index + 1]) for r in table.rows],
                    name=arm,
                    marker=dict(color=color),
                )
            )
        figures.append(layout(figure, title, "KL weight, noise", axis))
    return figures


@entry(
    "capacity",
    "2026-12-08",
    "health",
    "Energy at a 30x learning rate",
    "At lr 0.1 the setpoint error keeps a layer working (error 0.22-0.27 vs plain 0.65); "
    "energy without it diverges. "
    "When nothing is wasted, the priors cost capacity.",
    [q("docs/results/2026-12-08-capacity.md")],
    docs=["docs/results/2026-12-08-setpoint-lr.md"],
)
def capacity(context):
    table = find_table(context.quartz("docs/results/2026-12-08-capacity.md"), first_column="arm (SiLU)")
    arms = table.column("arm (SiLU)")
    cells = table.column("1e-1")
    values = [number(c) for c in cells]
    colors = [
        CRITICAL if "diverge" in c else (GRAY if arm == "plain" else SERIES[0])
        for arm, c in zip(arms, cells, strict=True)
    ]
    figure = go.Figure(bars(arms, values, colors, horizontal=True, text=[f"{v:.3f}" for v in values]))
    figure.update_yaxes(autorange="reversed")
    reference_line(figure, values[0], "plain", axis="x")
    return [
        layout(
            figure,
            "Unexplained variance at lr 0.1, width 64 (lower is better; red: diverges)",
            "fraction of variance unexplained (log)",
            None,
            x_log=True,
            legend=False,
            height=420,
        )
    ]


@entry(
    "layer-closing",
    "2026-12-08",
    "health",
    "Which runs close their last layer",
    "Setpoint-error runs (A8, A8b, A8c) leave 60-97% of the last block's neurons rarely on (base 34%); "
    "B1c keeps it open (15%).",
    [q("docs/results/2026-12-08-layer-waste-and-agency.md")],
)
def layer_closing(context):
    text = context.quartz("docs/results/2026-12-08-layer-waste-and-agency.md").read_text(encoding="utf-8")
    section = text.split("Rarely on", 1)[1].split("```", 2)[1]
    runs, grid = [], []
    for row in section.strip().splitlines():
        name, values = row.split("[", 1)
        runs.append(name.strip())
        grid.append(numbers(values))
    figure = go.Figure(
        go.Heatmap(
            z=grid,
            y=runs,
            x=list(range(1, len(grid[0]) + 1)),
            colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
            zmin=0,
            zmax=100,
            colorbar=dict(title=dict(text="% rarely on", font=dict(color=INK_2, size=12)), ticksuffix="%"),
            xgap=2,
            ygap=2,
            hovertemplate="%{y}, layer %{x}: %{z}% of neurons open on <1% of patches<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed")
    return [
        layout(
            figure, "Neurons open on under 1% of patches, per layer", "layer", None, height=360, legend=False
        )
    ]


# ---------------------------------------------------------------- traps


@entry(
    "trap-ranking",
    "2026-12-15",
    "traps",
    "Which reward ranks the trap's escape actions",
    "On the death screen every surprise-bearing reward ranks effective actions at the ceiling; "
    "the policy's own log-prob ranks below chance.",
    [q("docs/results/2026-12-15-trap-ranking.md")],
)
def trap_ranking(context):
    table = find_table(context.quartz("docs/results/2026-12-15-trap-ranking.md"), first_column="reward")
    rewards = [re.sub(r"\s*\(.*\)", "", r) for r in table.column("reward")]
    figure = go.Figure(
        [
            go.Bar(
                x=rewards,
                y=[number(c) for c in table.column("base kb")],
                name="keyboard path",
                marker=dict(color=SERIES[0]),
            ),
            go.Bar(
                x=rewards,
                y=[number(c) for c in table.column("base mouse")],
                name="mouse path",
                marker=dict(color=SERIES[1]),
            ),
        ]
    )
    reference_line(figure, 1, "chance (1)")
    reference_line(figure, 2.6, "ceiling (~2.6)")
    return [layout(figure, "Ranking gain g on the base model (v3)", None, "g", height=380)]


@entry(
    "dose",
    "2026-12-16",
    "traps",
    "Energy dose is a timescale; the site setpoint is the problem",
    "With one setpoint per site, 15% of MLP neurons end up forced at every dose; per-neuron setpoints keep "
    "forcing in play under 0.3%.",
    [q("docs/results/2026-12-16-energy-dose-study.md")],
)
def dose(context):
    table = find_table(context.quartz("docs/results/2026-12-16-energy-dose-study.md"), first_column="start")
    doses = [number(h) for h in table.header[3:]]
    figure = go.Figure()
    start = ""
    color_index = 0
    wanted = {
        ("long-running actor, site setpoint", "MLP", "play"): "one setpoint per site: MLP, play",
        ("per-neuron setpoints (trained limit)", "MLP", "play"): "per-neuron setpoints: MLP, play",
        (
            "per-neuron setpoints (trained limit)",
            "merger",
            "menu (static)",
        ): "per-neuron: merger, static menu",
        ("from rest (learner windows)", "MLP", "play"): "learner from rest: MLP, play",
    }
    for row in table.rows:
        start = row[0] or start
        name = wanted.get((start, row[2], row[1]))
        if name is None:
            continue
        values = [number(c) for c in row[3:]]
        values = [v if v and v > 0 else None for v in values]
        figure.add_trace(line(doses, values, name, SERIES[color_index % len(SERIES)]))
        color_index += 1
    return [
        layout(
            figure,
            "Predicted % of neurons forced to fire",
            "dose (log)",
            "% forced up (log)",
            x_log=True,
            y_log=True,
            height=440,
        )
    ]


ARM_COLORS = {"ENR": SERIES[0], "ENP1": SERIES[1], "ENP2": SERIES[2], "ENP3": SERIES[3], "ENP1L3": SERIES[4]}


@entry(
    "setup-study",
    "2026-12-18",
    "traps",
    "Energy setup on Minecraft: 5 arms x 3 seeds",
    "Per-neuron setpoints with actor energy off (ENP1, ENP1L3) loop: up to 55% of the time in loops >10 s, "
    "stretches up to 11 min. With actor energy on (ENP2, ENP3), no loop passes 1 min.",
    [q("docs/results/2026-12-18-energy-setup-study.md")],
)
def setup_study(context):
    path = context.quartz("docs/results/2026-12-18-energy-setup-study.md")
    loops_table = find_table(path, heading="Loop length")
    trap_table = find_table(path, heading="Traps")
    runs = [r for r in loops_table.column("run") if r != "Root_g"]
    loop_share = {r[0]: number(r[1]) * 100 for r in loops_table.rows}
    escapes = {}
    for row in trap_table.rows:
        traps, escaped = number(row[1]), number(row[2])
        escapes[row[0]] = 100 * escaped / traps if traps else None
    colors = [ARM_COLORS[re.sub(r"_n\d$", "", r)] for r in runs]
    figure = go.Figure(bars(runs, [loop_share[r] for r in runs], colors))
    second = go.Figure(bars(runs, [escapes.get(r) for r in runs], colors))
    return [
        layout(figure, "Time in action loops longer than 10 s", None, "% of wall time", legend=False),
        layout(second, "Chat traps escaped", None, "% of traps", legend=False),
    ]


@entry(
    "actor-combos",
    "2026-12-20",
    "traps",
    "Actor energy combos and effect-reward fixes",
    "Floor + frustration + effect reward escapes the most traps (75%; rerun 77%). Both fixes that cut the "
    "menu-opening also cut escapes, so the plain version stays.",
    [q("docs/results/2026-12-20-energy-actor-combos.md")],
)
def actor_combos(context):
    path = context.quartz("docs/results/2026-12-20-energy-actor-combos.md")
    health = find_table(path, heading="Health card")
    efx = find_table(path, heading="Effect reward fixes", index=1)
    points = []
    for table in (health, efx):
        for row in table.rows:
            name = re.sub(r"\s*\(.*\)", "", row[0])
            if name in [p[0] for p in points] or name.startswith("no-training"):
                continue
            share = number(row[table.column_index("escaped")])
            traps = number(row[table.column_index("traps")])
            if share is not None:
                points.append((name, share * 100, traps))
    points.sort(key=lambda p: -p[1])
    chosen = {"ENL33FN", "EFX_ctl"}
    figure = go.Figure(
        bars(
            [p[0] for p in points],
            [p[1] for p in points],
            [SERIES[0] if p[0] in chosen else GRAY for p in points],
            text=[f"{p[2]:.0f}" for p in points],
        )
    )
    return [
        layout(
            figure,
            "Traps escaped per run (bar label: traps met; blue: chosen setup)",
            None,
            "% of traps escaped",
            legend=False,
        )
    ]


# ---------------------------------------------------------------- small models


@entry(
    "encoder",
    "2026-12-21",
    "small",
    "Column encoder: next-frame prediction from zero or random init",
    "Zero init learns but its tokens read out at 8-10% vs 14% for random init (chance 1%). "
    "Biasing the loss toward change raised readout to 16.5%; the simpler uniform loss was chosen.",
    [q("docs/results/2026-12-21-column-encoder.md")],
)
def encoder(context):
    path = context.quartz("docs/results/2026-12-21-column-encoder.md")
    long_table = find_table(path, heading="2. Two hours")
    arms = long_table.column("arm")
    readout = [number(c) for c in long_table.column("readout")]
    colors = [SERIES[1] if a.startswith("zero") else SERIES[0] for a in arms]
    first = go.Figure(bars(arms, readout, colors, text=[f"{v}%" for v in readout]))
    reference_line(first, 11.5, "pixels (11.5%)")
    weight_table = find_table(path, heading="4. Why", first_column="loss weight")
    weights = [w.replace("**", "") for w in weight_table.column("loss weight")]
    weight_readout = [number(c) for c in weight_table.column("readout")]
    second = go.Figure(
        bars(weights, weight_readout, [SERIES[0]] * len(weights), text=[f"{v}%" for v in weight_readout])
    )
    reference_line(second, 11.5, "pixels (11.5%)")
    return [
        layout(
            first, "UCF-101 readout after 2 h (orange: zero init)", None, "readout accuracy (%)", legend=False
        ),
        layout(
            second,
            "Readout by loss weighting (random init, 20 min)",
            None,
            "readout accuracy (%)",
            legend=False,
        ),
    ]


@entry(
    "merged-tokens",
    "2026-12-22",
    "small",
    "What the merged tokens keep (3D)",
    "Merger objectives choose what is kept: VICReg and JEPA drop motion and read out best; JEPA+VICReg keeps "
    "2-4x the motion for ~3 points less readout. Drag to rotate.",
    [q("docs/results/2026-12-22-merged-token-information.md")],
)
def merged_tokens(context):
    table = find_table(
        context.quartz("docs/results/2026-12-22-merged-token-information.md"), heading="Results"
    )
    points = []
    for row in table.rows:
        name = row[0].replace("↳ ", "")
        if "all batches" in name or "same early batches" in name:
            continue
        values = [numbers(c) for c in row[1:5]]
        count = min(len(v) for v in values)
        split = re.search(r"\(([^()/]+) / ([^()/]+)\)", name)
        steps = re.findall(r"(\d+(?:\.\d+)?k)", name)
        if count == 1:
            labels = [name]
        else:
            base = re.sub(r",?\s*\d+(\.\d+)?k\s*(/|→)\s*\d+k[^,]*", "", name).strip(", ")
            if split:
                parts = [split.group(1), split.group(2)]
                base = name[: split.start()].strip(", ")
            elif len(steps) >= count:
                parts = steps[:count]
            else:
                parts = ["10k base", "40k base"][:count]
            labels = [f"{base} @ {part}" for part in parts]
        for i in range(count):
            points.append((labels[i], values[0][i], values[1][i], values[2][i], values[3][i]))
    figure = go.Figure(
        go.Scatter3d(
            x=[p[1] for p in points],
            y=[p[2] for p in points],
            z=[p[3] for p in points],
            mode="markers",
            marker=dict(
                size=6,
                color=[p[4] for p in points],
                line=dict(color="#ffffff", width=1),
                colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
                colorbar=dict(title=dict(text="readout %", font=dict(color=INK_2, size=12))),
            ),
            hovertext=[
                f"{p[0]}<br>pixels R² {p[1]}<br>detail R² {p[2]}<br>change R² {p[3]}<br>readout {p[4]}%"
                for p in points
            ],
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    axis = dict(
        gridcolor="#e7e7e7", backgroundcolor="#ffffff", linecolor=AXIS, title_font=dict(size=12, color=INK_2)
    )
    layout(figure, "Linear R² per target (darker = higher readout)", legend=False, height=520)
    figure.update_layout(
        scene=dict(
            xaxis=dict(title="pixels R²", **axis),
            yaxis=dict(title="detail R²", **axis),
            zaxis=dict(title="change R²", **axis),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return [figure]


@entry(
    "craftax-first",
    "2026-12-22",
    "small",
    "Craftax first play: random vs zero init",
    "Random init collapsed to one action in 11 min; zero init never left the uniform policy "
    "(it behaves as a random agent).",
    [q("docs/results/2026-12-22-craftax-first-play.md")],
)
def craftax_first(context):
    table = find_table(context.quartz("docs/results/2026-12-22-craftax-first-play.md"), heading="Over time")
    minutes = [number(c) for c in table.column("min")]
    entropy = go.Figure(
        [
            line(minutes, [number(c) for c in table.column("random: entropy")], "random init", SERIES[0]),
            line(minutes, [number(c) for c in table.column("zero: entropy")], "zero init", SERIES[1]),
        ]
    )
    reference_line(entropy, 2.833, "uniform (2.833 nats)")
    coverage = go.Figure(
        [
            line(
                minutes, [number(c) for c in table.column("random: seen")], "random init: map seen", SERIES[0]
            ),
            line(minutes, [number(c) for c in table.column("zero: seen")], "zero init: map seen", SERIES[1]),
            line(
                minutes,
                [number(c) for c in table.column("random: ach")],
                "random init: achievements",
                SERIES[0],
                dash="dot",
            ),
            line(
                minutes,
                [number(c) for c in table.column("zero: ach")],
                "zero init: achievements",
                SERIES[1],
                dash="dot",
            ),
        ]
    )
    return [
        layout(entropy, "Policy entropy", "minute", "nats"),
        layout(coverage, "Coverage (16 worlds)", "minute", "%"),
    ]


AGENT_GROUP_COLORS = [
    ("control: uniform", GRAY),
    ("control", SERIES[1]),
    ("C-TeC reward", SERIES[2]),
    ("our agent", SERIES[0]),
]


def ablation_group(arm, change):
    if arm == "uniform_policy":
        return "control: uniform"
    if change.startswith("control"):
        return "control"
    if arm.startswith("ctec_drive"):
        return "C-TeC reward"
    return "our agent"


@entry(
    "craftax-ablations",
    "2026-12-25",
    "small",
    "Craftax ablation matrix: 16 arms x 3 seeds",
    "No arm of our agent beats the uniform policy on achievements per life; zero init beats LeCun on every "
    "coverage measure; removing Twitch is worst. Frozen-target novelty and C-TeC on its own GRU lead.",
    [q("docs/results/2026-12-25-craftax-ablations.md")],
)
def craftax_ablations(context):
    table = find_table(context.quartz("docs/results/2026-12-25-craftax-ablations.md"), heading="Mean")
    arms = table.column("arm")
    groups = [ablation_group(a, c) for a, c in zip(arms, table.column("what changes"), strict=True)]
    figures = []
    for column, title, reference in [
        ("seen", "Map seen (mean ± sd, 3 seeds)", None),
        ("ach. per life", "Achievements per life (of 22)", 11.6),
    ]:
        means = [number(c, 0) for c in table.column(column)]
        sds = [number(c, 1) for c in table.column(column)]
        order = sorted(range(len(arms)), key=lambda i: -means[i])
        figure = go.Figure()
        for group, color in AGENT_GROUP_COLORS:
            index = [i for i in order if groups[i] == group]
            figure.add_trace(
                go.Bar(
                    y=[arms[i] for i in index],
                    x=[means[i] for i in index],
                    orientation="h",
                    name=group,
                    marker=dict(color=color),
                    error_x=dict(
                        type="data", array=[sds[i] for i in index], color=INK_2, thickness=1.2, width=3
                    ),
                    hovertemplate="%{y}: %{x}%<extra></extra>",
                )
            )
        figure.update_yaxes(
            categoryorder="array", categoryarray=[arms[i] for i in order], autorange="reversed"
        )
        if reference:
            reference_line(figure, reference, "uniform policy", axis="x")
        figures.append(layout(figure, title, "%", None, height=520))
    return figures


@entry(
    "craftax-curves",
    "2026-12-25",
    "small",
    "Craftax learning curves",
    "Map seen over training, per arm, mean over seeds (from the run logs).",
    [("learning_curves.py", QUARTZ, "tools/learning_curves.py")],
)
def craftax_curves(context):
    runs_dir = context.craftax_runs
    if runs_dir is None or not runs_dir.exists():
        context.gap(
            "craftax-curves",
            "Craftax run logs (log.jsonl per run, Bee ~/results_data/craftax/abl/) are not "
            "on GitHub. Rebuild with --craftax-runs DIR to draw these curves.",
        )
        return []
    from learning_curves import curve

    arms = {}
    for run in sorted(runs_dir.iterdir()):
        if (run / "log.jsonl").exists():
            arms.setdefault(re.sub(r"_s\d+$", "", run.name), []).append(run)
    figure = go.Figure()
    for index, (arm, runs) in enumerate(sorted(arms.items())):
        color = SERIES[index % len(SERIES)]
        for seed_index, run in enumerate(runs):
            steps, seen = curve(run, "seen")
            figure.add_trace(
                go.Scatter(
                    x=steps,
                    y=seen * 100,
                    mode="lines",
                    name=arm,
                    legendgroup=arm,
                    showlegend=seed_index == 0,
                    line=dict(color=color, width=1.5),
                    hovertemplate=f"{run.name}: %{{y:.1f}}%<extra></extra>",
                )
            )
    return [
        layout(
            figure,
            "Map seen over training (one line per seed)",
            "steps or decisions per world",
            "% of map seen",
            height=480,
        )
    ]


# ---------------------------------------------------------------- helpers


def short(text, limit):
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def milestone_list(milestones, repo):
    rows = []
    for date, pr, what in milestones:
        number_part = pr.split("/")[0].split("-")[0].lstrip("#")
        link = f'<a href="https://github.com/{repo}/pull/{number_part}">{pr}</a> ' if pr else ""
        rows.append(f'<li><span class="date">{date}</span> {link}{what}</li>')
    return '<ul class="milestones">' + "".join(rows) + "</ul>"
