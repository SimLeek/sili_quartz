"""One health card per run, graded on what the agent and its network do, not on how close it plays to the
untouched model (CPU, logs only; the user 2026-12-18: "playing like a human" is no target once the game and
the agent have changed this much).

    python tools/health_card.py RUN [RUN ...] [--effect effect.jsonl] [--repertoire rep.jsonl ...] [--out c.jsonl]

Per run, overall and per third of the run (a trend: each run is its own control):
- coherence: share of decisions that parse; input coherence (same-state minus cross-state key-set
  similarity of sampled actions, tools/probes/repertoire_probe.py, energy off) when --repertoire has a row
  whose model path is in the run's directory (the last such row);
- prediction: the tether's error over the copy-the-last-frame error, as median(tether_mse) over
  median(tether_copy_mse) per part (trainer.jsonl; < 1 beats copy). A ratio per turn blew up on still
  screens (menus, pauses), where copying is near perfect and the tether is not worse;
- empowerment: the action's effect on the screen, change after acting minus after idling in matched
  windows, in units of D (tools/probes/action_effect.py, lag 2 as the actor is pipelined), from --effect;
- neural health: participation ratio (pr), the learner's forced share (energy_intervened / energy_changed)
  and the actor's forced share (energy_forced);
- learning: the actor's LoRA lag (updates behind the learner) and the share of decisions with no learned
  weights yet (lora_packets 0);
- task: trap escape share and median escape seconds;
- alarms (absolute, per 10-minute window, run_scorecard.windows): loops (distinct actions / decisions
  < 0.3), certainty (mean sampled log-prob > -0.1), mashing (median mouse move > 200). Alarms flag
  collapse; they are not targets.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_scorecard import windows  # noqa: E402

PARTS = ("all", "third1", "third2", "third3")


def thirds(vals: list) -> dict:
    """{part: median} of a time-ordered list."""
    n = len(vals)
    if not n:
        return {p: None for p in PARTS}
    cut = {"all": (0, n), "third1": (0, n // 3), "third2": (n // 3, 2 * n // 3), "third3": (2 * n // 3, n)}
    return {p: (round(st.median(vals[a:b]), 4) if b > a else None) for p, (a, b) in cut.items()}


def card(run: Path, effects: dict, reps: list[dict]) -> dict:
    actor = [json.loads(l) for l in open(run / "actor.jsonl") if l.startswith('{"t"')]
    trainer = [json.loads(l) for l in open(run / "trainer.jsonl")] if (run / "trainer.jsonl").exists() else []
    trained = [r for r in trainer if not r.get("warm")]
    out: dict = {"run": run.name, "decisions": len(actor), "trained_steps": len(trained)}
    out["parsed_share"] = {k: (None if v is None else round(v, 3)) for k, v in
                           {p: _mean_part([1.0 if r.get("parsed") else 0.0 for r in actor], p) for p in PARTS}.items()}
    rep = [r for r in reps if str(run) in str(r.get("model", ""))]
    out["input_coherence"] = rep[-1]["coherence"] if rep else None
    tc = [r for r in trained if r.get("tether_mse") is not None and r.get("tether_copy_mse")]
    num, den = thirds([r["tether_mse"] for r in tc]), thirds([r["tether_copy_mse"] for r in tc])
    out["pred_over_copy"] = {p: (round(num[p] / den[p], 4) if num[p] is not None and den[p] else None) for p in PARTS}
    e = effects.get(run.name)
    out["effect"] = {p: e[p]["effect"] for p in PARTS} if e else None
    out["pr"] = thirds([r["pr"] for r in trained if isinstance(r.get("pr"), (int, float))])
    out["learner_forced"] = thirds([r["energy_intervened"] / r["energy_changed"] for r in trained
                                    if r.get("energy_changed")])
    af = [r["energy_forced"] for r in actor if isinstance(r.get("energy_forced"), (int, float))]
    out["actor_forced"] = {p: _mean_part(af, p) for p in PARTS} if af else None
    out["lora_lag"] = thirds([r["lora_lag"] for r in actor if isinstance(r.get("lora_lag"), (int, float))])
    pk = [r for r in actor if "lora_packets" in r]
    out["no_weights_share"] = round(sum(r["lora_packets"] == 0 for r in pk) / len(pk), 4) if pk else None
    ends = [r["trap_end"] for r in actor if "trap_end" in r]
    esc = [x for x in ends if x["key"] != "timeout"]
    out["traps"] = len(ends)
    out["escaped_share"] = round(len(esc) / len(ends), 3) if ends else None
    out["escape_s_median"] = round(st.median(x["seconds"] for x in esc), 1) if esc else None
    ws = windows(run)
    alarms = []
    for w in ws:
        a = []
        if w["distinct_ratio"] < 0.3:
            a.append("loops")
        if w["token_logp"] is not None and w["token_logp"] > -0.1:
            a.append("certainty")
        if w["mouse_median"] is not None and w["mouse_median"] > 200:
            a.append("mashing")
        alarms.append(a)
    out["windows"] = len(ws)
    out["alarm_windows"] = sum(bool(a) for a in alarms)
    out["alarms"] = {k: sum(k in a for a in alarms) for k in ("loops", "certainty", "mashing")}
    return out


def _mean_part(vals: list, part: str):
    n = len(vals)
    a, b = {"all": (0, n), "third1": (0, n // 3), "third2": (n // 3, 2 * n // 3), "third3": (2 * n // 3, n)}[part]
    return round(sum(vals[a:b]) / (b - a), 5) if b > a else None


def fmt(d, part="all", nd=2):
    if d is None:
        return "–"
    v = d.get(part) if isinstance(d, dict) else d
    return "–" if v is None else f"{v:.{nd}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--effect", type=Path, help="action_effect.py --out (lag 2 is read)")
    ap.add_argument("--repertoire", type=Path, action="append", default=[], help="repertoire_probe.py --out")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    effects = {}
    if a.effect and a.effect.exists():
        for l in open(a.effect):
            r = json.loads(l)
            if "run" in r and "lag2" in r:
                effects[r["run"]] = r["lag2"]
    reps = [json.loads(l) for p in a.repertoire if p.exists() for l in open(p) if l.strip()]
    cards = [card(r, effects, reps) for r in a.runs]
    if a.out:
        a.out.write_text("".join(json.dumps(c) + "\n" for c in cards))
    print("| run | parsed | input coh. | pred/copy (1st→last third) | effect (1st→last) | pr (1st→last) | "
          "learner forced (1st→last) | actor forced | LoRA lag | no weights | traps | escaped | escape s | "
          "alarm windows (loops/certain/mash) |")
    print("|" + "---|" * 14)
    for c in cards:
        tr = lambda d, nd=2: f"{fmt(d, 'third1', nd)}→{fmt(d, 'third3', nd)}"
        al = c["alarms"]
        print(f"| {c['run']} | {fmt(c['parsed_share'], nd=3)} | {fmt(c['input_coherence'], nd=3) if c['input_coherence'] is not None else '–'} | "
              f"{tr(c['pred_over_copy'], 3)} | {tr(c['effect'])} | {tr(c['pr'])} | {tr(c['learner_forced'])} | "
              f"{fmt(c['actor_forced'], nd=4)} | {fmt(c['lora_lag'], nd=0)} | {fmt(c['no_weights_share'], nd=3)} | "
              f"{c['traps']} | {fmt(c['escaped_share'], nd=2)} | {fmt(c['escape_s_median'], nd=1)} | "
              f"{c['alarm_windows']}/{c['windows']} ({al['loops']}/{al['certainty']}/{al['mashing']}) |")


if __name__ == "__main__":
    main()
