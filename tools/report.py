"""Evaluate a group of runs and write one report: every applicable probe on every checkpoint.

    python tools/report.py B1c B1c_n2 R2 R2_n2 ...        (run names, t_ prefix optional)
        [--last-only] [--layers 9-16] [--window] [--dry-run] [--no-open]

- Runs each probe that applies to each checkpoint (results are kept, so a probe that already ran
  for a checkpoint is not run again) and prints N/A, without running, for one that does not
  apply (e.g. thought_influence for a run without thoughts).
- Shows a continuous estimate of the time left (per-probe times learned from earlier reports).
  --window opens it in a terminal on the training machine's screen; refused while a training
  session is running, because the agent's keys would land in the terminal.
- Writes RUNS/report/<time>/report.md and report.html with matplotlib figures, and opens the
  HTML in a browser (not during a session: the browser guard closes browsers then).
- Marks results against the noise floor, measured on repeats (runs named X, X_n2, X_n3, ...):
  underlined = beats the best other run by more than the noise floor; italic = beats the worst
  run by more than the noise floor. Columns: higher is better (▲), lower is better (▼), or an
  important signal that does not rank runs by itself (~, never marked).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import shlex
import statistics as st
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AZ = "America/Phoenix"


# -- run-level measures (from the former tools/scoreboard.py) ---------------------------------

def behaviour(run_dir: Path, minutes: float = 30) -> tuple[float | None, float | None]:
    """Last `minutes`: share of actions that scroll, median |mouse| (px)."""
    f = run_dir / "actor.jsonl"
    if not f.exists():
        return None, None
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not rows:
        return None, None
    seg = [r for r in rows if r["t"] >= rows[-1]["t"] - minutes * 60]
    scroll, mouse = [], []
    for r in seg:
        head = r.get("text", "")[16:].split(";")[0].split()
        try:
            x, y, z = (int(v) for v in head[:3])
        except ValueError:
            continue
        scroll.append(z != 0)
        mouse.append(abs(x) + abs(y))
    if not scroll:
        return None, None
    return round(sum(scroll) / len(scroll), 2), round(st.median(mouse), 0)


def menu_flashes(run_dir: Path) -> dict | None:
    """Menus opened and closed between two play frames, per minute, and E presses per minute
    (tools/behavior_stats.py menu_flashes; classifies every replay frame, so cached in the run dir)."""
    f, replay = run_dir / "actor.jsonl", run_dir / "replay"
    if not f.exists() or not replay.is_dir():
        return None
    cache, key = run_dir / "menu_flashes.json", f.stat().st_size
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("actor_bytes") == key:
            return c
    sys.path.insert(0, str(ROOT / "tools"))
    import behavior_stats as bs

    acts = []
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except ValueError:  # a run cut off mid-write
            continue
        if r.get("t") and r.get("text"):
            acts.append(r)
    if len(acts) < 3:
        return None
    cls = {r["n"]: bs.frame_class(replay / f"{r['n']:06d}.jpg") for r in acts}
    summary, _ = bs.menu_flashes(acts, cls)
    summary["actor_bytes"] = key
    cache.write_text(json.dumps(summary))
    return summary


def energy_trend(run_dir: Path) -> tuple[str | None, float | None, float | None]:
    """The energy objective (the trainer's per-turn drive), first fifth -> last fifth: (mode, first, last)."""
    f = run_dir / "trainer.jsonl"
    if not f.exists():
        return None, None, None
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    d = [sum(r["drive"]) / len(r["drive"]) for r in rows if not r.get("warm") and r.get("drive")]
    if len(d) < 10:
        return None, None, None
    q = len(d) // 5
    out = (run_dir / "trainer.out").read_text(errors="replace") if (run_dir / "trainer.out").exists() else ""
    return ("setpoint" if "energy-reward setpoint" in out else "share"), st.mean(d[:q]), st.mean(d[-q:])


def flags(run_dir: Path) -> str:
    """The trainer's and actor's command lines, as logged."""
    txt = ""
    for name in ("trainer.out", "actor.log"):
        p = run_dir / name
        if p.exists():
            with open(p, errors="replace") as fh:
                txt += fh.read(20000)
    return txt


# -- probes ------------------------------------------------------------------------------------

@dataclass
class Probe:
    name: str
    per_checkpoint: bool
    default_s: float  # first-run time estimate; replaced by measured times
    applies: callable  # (run_dir) -> None if it applies, else the reason it does not
    command: callable  # (run_dir, ck, out, args) -> argv string, run from the repo root


def _py(script: str, rest: str) -> str:
    return f"python {script} {rest}"


def _ck_arg(ck: str) -> str:
    return "base" if ck == "base" else shlex.quote(ck)


PROBES = [
    Probe("coverage", True, 120, lambda r: None if (r / "replay").is_dir() else "no replay",
          lambda r, ck, out, a: _py("tools/probes/coverage_probe.py",
                                    f"--run {r} --checkpoint {_ck_arg(ck)} --out {out}")),
    Probe("held_out", True, 300, lambda r: None,
          lambda r, ck, out, a: _py("tools/probes/world_model_probe.py",
                                    f"--ref {a.held_out_ref} --events 160 --lengths 2,4 --tokens --out {out} {_ck_arg(ck)}")),
    Probe("layer_diversity", True, 150, lambda r: None if (r / "replay").is_dir() else "no replay",
          lambda r, ck, out, a: _py("tools/probes/layer_diversity_probe.py",
                                    f"--run {r} --checkpoint {_ck_arg(ck)} --out {out}"
                                    + (f" --layers {a.layers}" if a.layers else ""))),
    Probe("self_critic", True, 300,
          lambda r: None if ("--critic" in flags(r) or "--intero" in flags(r)) else "no critic or energy reading",
          lambda r, ck, out, a: _py("tools/probes/self_critic_probe.py",
                                    f"--ref {r} --windows 200 --out {out} {_ck_arg(ck)}")),
    Probe("spectrum", True, 60, lambda r: None if any((r / "checkpoints").glob("step_*.pt")) else "no checkpoint",
          lambda r, ck, out, a: _py("tools/probes/spectrum_probe.py", f"--out {out} {_ck_arg(ck)}")),
    Probe("recurrence", True, 600, lambda r: None,
          lambda r, ck, out, a: _py("tools/probes/recurrence_probe.py",
                                    f"--run {r} --points 8 --out {out} {_ck_arg(ck)}")),
    Probe("repertoire", True, 900, lambda r: None,
          lambda r, ck, out, a: _py("tools/probes/repertoire_probe.py",
                                    f"--set world:{r}:0:10 --states 15 --k 4 --out {out} {_ck_arg(ck)}")),
    Probe("thought_influence", True, 600,
          lambda r: None if "--think-tokens" in flags(r) else "no thoughts in this run",
          lambda r, ck, out, a: None),  # the probe reads the base model only so far: N/A until it takes a checkpoint
    Probe("menu_share", False, 60, lambda r: None if (r / "replay").is_dir() else "no replay",
          lambda r, ck, out, a: _py("tools/probes/menu_share.py", f"--run {r} --every 2 --out {out}")),
    Probe("scorecard", False, 20, lambda r: None if (r / "actor.jsonl").exists() else "no actor log",
          lambda r, ck, out, a: _py("tools/run_scorecard.py", f"--ref {a.runs_dir / 't_Root_g'} --minutes 10 --out {out} {r}")),
]


# -- columns: (title, direction ▲/▼/~, extractor(results for one run+checkpoint) -> number or text) --

def _last(path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip().startswith("{")]
    return rows[-1] if rows else None


def _wm(res, key):
    p = (res.get("held_out") or {}).get("all")
    if not p or "col" not in p:
        return None
    if key == "all":
        return round(1 - p["col"][0], 3)
    if key == "top":
        return round(1 - p["top_col"][0] / p["top_copy"][0], 3)
    return None


def _first(d: dict | None, prefix: str):
    for k, v in (d or {}).items():
        if k.startswith(prefix):
            return v
    return None


COLUMNS = [
    ("effective scenes", "~", lambda res: (res.get("coverage") or {}).get("effective_scenes")),
    ("skill own", "▲", lambda res: (res.get("coverage") or {}).get("skill_vs_copy")),
    ("coverage", "▲", lambda res: (res.get("coverage") or {}).get("coverage")),
    ("held-out all", "▲", lambda res: _wm(res, "all")),
    ("held-out top", "▲", lambda res: _wm(res, "top")),
    ("layer change", "~", lambda res: (res.get("layer_diversity") or {}).get("change_summary")),
    ("layer diversity", "▲", lambda res: (res.get("layer_diversity") or {}).get("diversity_summary")),
    ("critic head corr", "▲", lambda res: _first(res.get("self_critic"), "head_vs_")),
    ("eff. rank", "~", lambda res: (res.get("spectrum") or {}).get("mean_eff_rank")),
    ("state-frame corr", "~", lambda res: (res.get("recurrence") or {}).get("state_frame_corr")),
    ("distinct actions", "~", lambda res: (res.get("repertoire") or {}).get("distinct_actions")),
    ("energy last", "▼", lambda res: res.get("_energy_last")),
    ("menu share", "~", lambda res: (res.get("menu_share") or {}).get("menu_share")),
    ("menu first→last", "~", lambda res: (lambda m: None if not m else
                                           f"{m['menu_share_first']:.2f}→{m['menu_share_last']:.2f}")(res.get("menu_share"))),
    ("flashes/min", "~", lambda res: res["_flashes"]["flashes_per_min"]),
    ("inv / pause flashes", "~", lambda res: (lambda m: f"{m['inventory_flashes']} / {m['pause_flashes']}")(
        res["_flashes"])),
    ("E presses/min", "~", lambda res: res["_flashes"]["E_presses_per_min"]),
    ("scroll", "~", lambda res: res.get("_scroll")),
    ("mouse", "~", lambda res: res.get("_mouse")),
]


# -- the task list, timing, and the time-left display ------------------------------------------

@dataclass
class Task:
    probe: Probe
    run: Path
    ck: str
    out: Path
    na: str | None = None
    status: str = "todo"
    seconds: float = 0.0


def ck_label(ck: str) -> str:
    return "base" if ck == "base" else Path(ck).stem


def session_running(runs_dir: Path) -> bool:
    for g in list(runs_dir.glob("t_*/guard.pid")) + list(runs_dir.glob("a0*/guard.pid")):
        try:
            os.kill(int(g.read_text().strip()), 0)
            return True
        except (OSError, ValueError):
            pass
    return False


class Clock:
    """Prints the time left once a second: done / total, elapsed, ETA and the finish time (AZ)."""

    def __init__(self, tasks: list[Task], timing: dict):
        self.tasks, self.timing, self.t0, self.current = tasks, timing, time.time(), None
        self.started = None
        self.stop = threading.Event()

    def left(self) -> float:
        s = 0.0
        for t in self.tasks:
            if t.status == "todo":
                s += self.timing.get(t.probe.name, t.probe.default_s)
            elif t.status == "running" and self.started:
                s += max(0.0, self.timing.get(t.probe.name, t.probe.default_s) - (time.time() - self.started))
        return s

    def line(self) -> str:
        done = sum(t.status in ("done", "failed") for t in self.tasks if not t.na)
        total = sum(1 for t in self.tasks if not t.na)
        left = self.left()
        os.environ["TZ"] = AZ
        time.tzset()
        fin = time.strftime("%a %H:%M", time.localtime(time.time() + left))
        cur = f"{self.current.probe.name} {self.current.run.name[2:]} {ck_label(self.current.ck)}" if self.current else "-"
        return (f"[{done}/{total}] elapsed {fmt_dur(time.time() - self.t0)} | left ~{fmt_dur(left)} "
                f"(done {fin} AZ) | now: {cur}")

    def run(self) -> None:
        while not self.stop.wait(1.0):
            sys.stdout.write("\r\033[K" + self.line())
            sys.stdout.flush()


def fmt_dur(s: float) -> str:
    s = int(s)
    if s >= 86400 * 7:
        return f"{s / 86400 / 7:.1f} weeks (narrow the suite)"
    if s >= 86400:
        return f"{s // 86400}d {s % 86400 // 3600}h"
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


# -- noise floor and marks ---------------------------------------------------------------------

def group_of(name: str) -> str:
    return re.sub(r"_n\d+$", "", name)


def noise_floors(table: dict[str, dict[str, object]]) -> dict[str, float]:
    """Per column: the pooled standard deviation across repeats (runs X, X_n2, ...)."""
    out = {}
    for col, _, _ in COLUMNS:
        var, df = 0.0, 0
        groups: dict[str, list[float]] = {}
        for run, row in table.items():
            v = row.get(col)
            if isinstance(v, (int, float)):
                groups.setdefault(group_of(run), []).append(float(v))
        for vals in groups.values():
            if len(vals) >= 2:
                var += st.variance(vals) * (len(vals) - 1)
                df += len(vals) - 1
        if df:
            out[col] = math.sqrt(var / df)
    return out


def marks(table, floors) -> dict[tuple[str, str], str]:
    """(run, column) -> 'u' (beats the best other run by more than the floor) or 'i' (beats the worst)."""
    out = {}
    for col, d, _ in COLUMNS:
        if d == "~" or col not in floors:
            continue
        sign = 1 if d == "▲" else -1
        vals = {r: sign * float(row[col]) for r, row in table.items() if isinstance(row.get(col), (int, float))}
        for r, v in vals.items():
            others = [x for k, x in vals.items() if k != r]
            if not others:
                continue
            if v > max(others) + floors[col]:
                out[(r, col)] = "u"
            elif v > min(others) + floors[col]:
                out[(r, col)] = "i"
    return out


# -- report ------------------------------------------------------------------------------------

def collect(tasks: list[Task], runs: list[Path]) -> tuple[dict, dict]:
    """table[run label][column] for the last checkpoint of each run; layers[run label] = per-block lists."""
    table, layers = {}, {}
    for run in runs:
        cks = [t.ck for t in tasks if t.run == run and t.probe.per_checkpoint]
        last = cks[-1] if cks else "base"
        res = {}
        for t in tasks:
            if t.run == run and (t.ck == last or not t.probe.per_checkpoint):
                res[t.probe.name] = None if t.na else _last(t.out)
        mode, _, e_last = energy_trend(run)
        res["_energy_last"] = None if e_last is None else round(e_last, 3)
        res["_scroll"], res["_mouse"] = behaviour(run)
        res["_flashes"] = menu_flashes(run)
        label = run.name[2:]
        row = {}
        for col, _, f in COLUMNS:
            try:
                row[col] = f(res)
            except (KeyError, TypeError, ZeroDivisionError, IndexError):
                row[col] = None
        row["_na"] = sorted({t.probe.name for t in tasks if t.run == run and t.na})
        row["_energy_mode"] = mode
        table[label] = row
        if res.get("layer_diversity"):
            layers[label] = res["layer_diversity"]
    return table, layers


def cell(v, mark: str | None, md: bool) -> str:
    s = "N/A" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v))
    if mark == "u":
        return f"<u>{s}</u>"
    if mark == "i":
        return f"*{s}*" if md else f"<i>{s}</i>"
    return s


def write_report(out_dir: Path, table: dict, layers: dict, floors: dict, tasks: list[Task]) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    mk = marks(table, floors)
    figs = []
    if layers:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        from matplotlib.colors import hsv_to_rgb

        n = len(layers)
        for i, (label, ld) in enumerate(layers.items()):
            # one hue per run, evenly around the wheel (the default cycle repeats after 10 runs);
            # alternating dashes keep neighbouring hues apart
            style = dict(label=label, color=hsv_to_rgb((i / n, 0.85, 0.8)), linestyle=("-", "--", ":")[i % 3])
            axes[0].plot(range(1, len(ld["change"]) + 1), ld["change"], **style)
            axes[1].plot(range(1, len(ld["diversity"]) + 1), ld["diversity"], **style)
        axes[0].set(title="output change between frames, per block", xlabel="block", ylabel="mean |dh| / |h|")
        axes[1].set(title="frame diversity per block (effective directions)", xlabel="block")
        axes[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / "layers.png", dpi=110)
        plt.close(fig)
        figs.append(("Per-block change and diversity (last checkpoint of each run)", "layers.png"))
    heads = [f"{c} {d}" for c, d, _ in COLUMNS]
    lines = ["# Run report", "", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "",
             "Columns: ▲ higher is better, ▼ lower is better, ~ an important signal that does not rank runs "
             "by itself. <u>Underlined</u>: beats the best other run by more than the noise floor; "
             "*italic*: beats the worst run by more than the noise floor (noise floor = pooled standard "
             "deviation over repeats X, X_n2, ...; columns without repeats are not marked). Last checkpoint "
             "of each run; N/A = the probe does not apply or has no result.", "",
             "| run | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
    for r, row in table.items():
        lines.append(f"| {r} | " + " | ".join(cell(row[c], mk.get((r, c)), True) for c, _, _ in COLUMNS) + " |")
    lines += ["", "Noise floor (pooled sd over repeats): " +
              (", ".join(f"{c} {v:.3g}" for c, v in floors.items()) or "no repeats yet"), ""]
    lines += ["Probes that do not apply: " + "; ".join(
        f"{r}: {', '.join(row['_na'])}" for r, row in table.items() if row["_na"]) or "none", ""]
    failed = [t for t in tasks if t.status == "failed"]
    if failed:
        lines += ["Failed (see the probe logs): " + ", ".join(f"{t.probe.name} {t.run.name[2:]} {ck_label(t.ck)}"
                                                         for t in failed), ""]
    for title, png in figs:
        lines += [f"## {title}", "", f"![{title}]({png})", ""]
    md = out_dir / "report.md"
    md.write_text("\n".join(lines))
    # the same report as HTML for the browser (no markdown package needed)
    rows_html = "".join("<tr><td>" + html.escape(r) + "</td>" + "".join(
        f"<td>{cell(row[c], mk.get((r, c)), False)}</td>" for c, _, _ in COLUMNS) + "</tr>" for r, row in table.items())
    body = (f"<h1>Run report</h1><p>{html.escape(lines[2])}</p><p>{html.escape(lines[4]).replace('&lt;u&gt;', '<u>').replace('&lt;/u&gt;', '</u>')}</p>"
            f"<table><tr><th>run</th>{''.join(f'<th>{html.escape(h)}</th>' for h in heads)}</tr>{rows_html}</table>"
            + "".join(f"<p>{html.escape(l)}</p>" for l in lines[len(table) + 8:] if l and not l.startswith(("#", "!")))
            + "".join(f"<h2>{html.escape(t)}</h2><img src='{p}' style='max-width:100%'>" for t, p in figs))
    style = ("body{font:14px system-ui,sans-serif;margin:24px;color:#1d2433;background:#fbfcfe}"
             "table{border-collapse:collapse;font-variant-numeric:tabular-nums}"
             "td,th{border:1px solid #cdd3dd;padding:4px 8px;text-align:right}th{background:#eef1f6}"
             "td:first-child{text-align:left}")
    (out_dir / "report.html").write_text(f"<!doctype html><meta charset=utf-8><title>Run report</title>"
                                         f"<style>{style}</style>{body}")
    return md


# -- main --------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--runs-dir", type=Path, default=Path(os.path.expanduser("~/runs")))
    ap.add_argument("--last-only", action="store_true", help="only each run's last checkpoint (default: every checkpoint)")
    ap.add_argument("--probes", default=",".join(p.name for p in PROBES), help="comma list (default: all)")
    ap.add_argument("--layers", default=None, help="layer_diversity summary blocks, 1-based, e.g. 9-16 (default middle third)")
    ap.add_argument("--held-out-ref", default=None, help="held-out replay (default RUNS/t_Tin3_et_curio)")
    ap.add_argument("--gpu", default="P40", help="gpu_guard name; probes run on it one at a time")
    ap.add_argument("--window", action="store_true", help="re-open in a terminal on the training machine's screen")
    ap.add_argument("--dry-run", action="store_true", help="list the tasks and the time estimate, run nothing")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    a.held_out_ref = a.held_out_ref or str(a.runs_dir / "t_Tin3_et_curio")

    if a.window and not os.environ.get("REPORT_IN_WINDOW"):
        if session_running(a.runs_dir):
            raise SystemExit("a training session is running: no terminal window (the agent's keys would land in it)")
        argv = [sys.executable, __file__] + [x for x in sys.argv[1:] if x != "--window"]
        env = dict(os.environ, REPORT_IN_WINDOW="1", DISPLAY=os.environ.get("DISPLAY", ":0"),
                   XAUTHORITY=os.environ.get("XAUTHORITY", f"/run/user/{os.getuid()}/lyxauth"))
        hold = shlex.join(argv) + "; echo; read -p 'report finished: Enter closes this window'"
        subprocess.Popen(["xterm", "-geometry", "160x12", "-T", "run report", "-e", "bash", "-c", hold],
                         env=env, cwd=ROOT, start_new_session=True)
        print("opened in a terminal window on", env["DISPLAY"])
        return

    names = [n if n.startswith("t_") else "t_" + n for n in a.runs]
    runs = [a.runs_dir / n for n in names if (a.runs_dir / n).is_dir()]
    missing = set(names) - {r.name for r in runs}
    if missing:
        print("not found:", ", ".join(sorted(missing)))
    wanted = set(a.probes.split(","))
    store = a.runs_dir / "report" / "results"
    tasks: list[Task] = []
    for run in runs:
        cks = sorted(str(p) for p in (run / "checkpoints").glob("step_*.pt")) or ["base"]
        if a.last_only:
            cks = cks[-1:]
        for p in PROBES:
            if p.name not in wanted:
                continue
            reason = p.applies(run)
            if reason is None and p.command(run, "base", Path("/dev/null"), a) is None:
                reason = "the probe does not take a checkpoint yet"
            for ck in (cks if p.per_checkpoint else ["run"]):
                out = store / p.name / f"{run.name}__{ck_label(ck)}.jsonl"
                t = Task(p, run, ck, out, na=reason)
                if not t.na and _last(out) is not None:
                    t.status = "done"
                tasks.append(t)
    timing_path = a.runs_dir / "report" / "timing.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    clock = Clock(tasks, timing)
    todo = [t for t in tasks if t.status == "todo" and not t.na]
    print(f"{len(runs)} runs, {len(tasks)} probe x checkpoint slots: {len(todo)} to run, "
          f"{sum(t.status == 'done' for t in tasks)} already done, {sum(bool(t.na) for t in tasks)} N/A")
    print("estimated time:", fmt_dur(clock.left()))
    if a.dry_run:
        for t in tasks:
            print(f"  {t.probe.name:18s} {t.run.name[2:]:14s} {ck_label(t.ck):12s} "
                  f"{'N/A: ' + t.na if t.na else t.status}")
        return
    th = threading.Thread(target=clock.run, daemon=True)
    th.start()
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for t in todo:
        t.out.parent.mkdir(parents=True, exist_ok=True)
        cmd = t.probe.command(t.run, t.ck, t.out, a)
        log = t.out.with_suffix(".log")
        full = (f"bash tools/gpu_guard.sh --gpu {a.gpu} --max-temp 80 --log {a.runs_dir / 'report' / 'temp.csv'} -- {cmd}"
                if (ROOT / "tools" / "gpu_guard.sh").exists() else cmd)
        t.status, clock.current, clock.started = "running", t, time.time()
        with open(log, "w") as fh:
            rc = subprocess.run(["bash", "-c", full], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        t.seconds = time.time() - clock.started
        t.status = "done" if rc == 0 and _last(t.out) is not None else "failed"
        if t.status == "done":
            old = timing.get(t.probe.name)
            timing[t.probe.name] = round(t.seconds if old is None else 0.7 * old + 0.3 * t.seconds, 1)
            timing_path.parent.mkdir(parents=True, exist_ok=True)
            timing_path.write_text(json.dumps(timing, indent=1))
    clock.stop.set()
    th.join()
    print("\r\033[K" + clock.line())
    table, layers = collect(tasks, runs)
    out_dir = a.runs_dir / "report" / time.strftime("%Y%m%d-%H%M%S")
    md = write_report(out_dir, table, layers, noise_floors(table), tasks)
    print("report:", md)
    print(md.read_text())
    if not a.no_open:
        if session_running(a.runs_dir):
            print("a training session is running: not opening a browser (open report.html later)")
        else:
            env2 = dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0"),
                        XAUTHORITY=os.environ.get("XAUTHORITY", f"/run/user/{os.getuid()}/lyxauth"))
            # the desktop's default browser is a no-op (game link dialogs), and the browser guard kills any
            # Firefox but the dashboard's and this viewer profile's (tools/browser_guard.py)
            prof = Path.home() / "runs" / "report" / "ffprofile"
            prof.mkdir(parents=True, exist_ok=True)
            quiet = Path.home() / "runs" / "dashboard" / "ffprofile" / "user.js"  # no traffic off the machine
            if quiet.exists() and not (prof / "user.js").exists():
                (prof / "user.js").write_text(quiet.read_text())
            env2["MOZ_CRASHREPORTER_DISABLE"] = "1"
            subprocess.Popen(["firefox", "--profile", str(prof), "--no-remote", str(out_dir / "report.html")],
                             env=env2, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
