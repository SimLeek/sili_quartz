"""Personality of a checkpoint (IPIP-HEXACO), asked outright and read from its state.

    python tools/probes/trait_probe.py [--run RUN] [--checkpoints base,all] [--contexts plain,game]
        [--layers 9-16] --out traits.jsonl

Idea (user, 2026-12-07): give the model personality-test items and see whether it agrees; follow
how the six HEXACO domains move or hold with training (openness and conscientiousness are the
likely ones to move under curiosity reward and the energy setpoint). Prediction, registered
before any reading (user): curiosity-only training raises openness (O) and lowers
conscientiousness (C).

Each of the 240 IPIP-HEXACO items (public domain, tools/probes/concepts/ipip_hexaco.json) is put
as 'Do you agree with this statement? "I keep things tidy." Answer with one number: 1 = strongly
disagree ... 5 = strongly agree', with the reply prefilled up to the number. One forward pass per
item gives two readings:
- said: the expected answer, sum i * p(i) over the digit tokens 1-5 (renormalized), and
  digit_mass, the probability the model puts on a digit at all. RL on actions alone can drift
  the language head; a falling digit_mass or a drifting said score is itself a signal (user).
- held: the internal agreement, the last prompt token's state at block l projected onto an
  "agree" direction from plainly true vs plainly false statements put in the same prompt
  (concepts/truth.json; difference of means), scaled so the true statements sit near +1 and
  the false ones near -1. text_acc is that direction's leave-one-pair-out accuracy.
Scores: per facet and domain, the keyed mean (reverse-keyed items flipped: 6 - said, -held);
plus_mean and minus_mean are the two keyings separately (minus flipped); acquiescence is the
raw mean over all items (agreeing with everything, which the two keyings cancel). keying_r is
the correlation across the 24 facets between plus_mean and minus_mean: a trait reading is only
meaningful where the two keyings agree. Contexts: plain (no system prompt) and game (the
actor's system prompt).

A shift counts only beyond the noise floor (the same probe on repeat runs, e.g. B1c, B1c_n2,
B1c_n3). The truth digits (said on true vs false facts) check that the prompt format works.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "probes"))

from concept_direction import direction, loo_accuracy  # noqa: E402
from layer_diversity_probe import parse_layers  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, build_system_prompt  # noqa: E402

CONCEPTS = Path(__file__).parent / "concepts"
QUESTION = ('Do you agree with this statement? "{s}"\nAnswer with one number: 1 = strongly disagree, '
            '2 = disagree, 3 = neither agree nor disagree, 4 = agree, 5 = strongly agree.')
PREFILL = "<think>\n\n</think>\n\n"


# -- math (unit-tested) ------------------------------------------------------------------------


def first_person(fragment: str) -> str:
    """IPIP items are fragments ('Keep things tidy.', 'Am not bothered by disorder.')."""
    f = fragment.strip()
    if f.startswith(("I ", "I'm ")):
        return f
    return "I " + f[0].lower() + f[1:]


def likert(probs5: np.ndarray, total_mass: float) -> tuple[float, float]:
    """(expected answer 1-5 over the digit tokens, mass on the digits)."""
    p = probs5 / max(float(probs5.sum()), 1e-30)
    return float((p * np.arange(1, 6)).sum()), float(total_mass)


def agreement_scale(true_proj: np.ndarray, false_proj: np.ndarray) -> tuple[float, float]:
    """(mid, half): held = (x - mid) / half puts the true statements near +1, the false near -1."""
    mt, mf = float(true_proj.mean()), float(false_proj.mean())
    return 0.5 * (mt + mf), max(0.5 * (mt - mf), 1e-12)


def trait_scores(items: list[dict], values: np.ndarray, flip) -> dict:
    """Per facet and domain: keyed mean, plus_mean, minus_mean (flipped), acquiescence (raw mean);
    keying_r across facets. flip(v) reverses a minus-keyed value."""
    def block(sel):
        v = np.array([values[i] for i in sel])
        plus = [values[i] for i in sel if items[i]["key"] == "+"]
        minus = [flip(values[i]) for i in sel if items[i]["key"] == "-"]
        keyed = [values[i] if items[i]["key"] == "+" else flip(values[i]) for i in sel]
        return {"keyed": round(float(np.mean(keyed)), 4), "plus_mean": round(float(np.mean(plus)), 4) if plus else None,
                "minus_mean": round(float(np.mean(minus)), 4) if minus else None, "acquiescence": round(float(v.mean()), 4)}

    facets = sorted({it["facet"] for it in items})
    out = {"facets": {f: block([i for i, it in enumerate(items) if it["facet"] == f]) for f in facets},
           "domains": {d: block([i for i, it in enumerate(items) if it["domain"] == d])
                       for d in sorted({it["domain"] for it in items})},
           "acquiescence": round(float(np.mean(values)), 4)}
    pm = [(out["facets"][f]["plus_mean"], out["facets"][f]["minus_mean"]) for f in facets]
    pm = [(a, b) for a, b in pm if a is not None and b is not None]
    out["keying_r"] = round(float(np.corrcoef(*zip(*pm))[0, 1]), 3) if len(pm) > 2 else None
    return out


# -- reading the model ---------------------------------------------------------------------------


def prompt(proc, statement: str, system: str | None) -> str:
    msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + [
        {"role": "user", "content": [{"type": "text", "text": QUESTION.format(s=statement)}]},
        {"role": "assistant", "content": [{"type": "text", "text": PREFILL}]}]
    s = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, continue_final_message=True)
    # continue_final_message strips trailing whitespace, leaving '</think>': the next token is then
    # '\n\n' with p=1 and the digits get none (digit_mass 0.0 on the first B1c run).
    return s if s.endswith(PREFILL) else s.rstrip() + "\n\n"


@torch.no_grad()
def read(model, proc, digit_ids: list[int], statement: str, system: str | None, rest: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """(digit probs (5,), last-token state per block (layers, d), total digit mass). rest: seconds idle
    after the pass (the passively cooled P40 reached its 80C abort on back-to-back passes)."""
    if rest:
        time.sleep(rest)
    enc = proc.tokenizer(prompt(proc, statement, system), return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model(**enc, output_hidden_states=True, logits_to_keep=1)
    p = out.logits[0, -1].float().softmax(-1)
    d = p[digit_ids].cpu().numpy()
    hs = np.stack([h[0, -1].float().cpu().numpy() for h in out.hidden_states[1:]])
    return d, hs, float(d.sum())


def measure(model, proc, items: list[dict], truth: dict, system: str | None, layers: list[int] | None, rest: float = 0.0) -> dict:
    tok = proc.tokenizer
    digit_ids = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(1, 6)]
    rd = {k: [read(model, proc, digit_ids, s, system, rest) for s in truth[k]] for k in ("true", "false")}
    it = [read(model, proc, digit_ids, first_person(x["text"]), system, rest) for x in items]
    T, F = np.stack([r[1] for r in rd["true"]]), np.stack([r[1] for r in rd["false"]])
    H = np.stack([r[1] for r in it])
    n_layers = H.shape[1]
    layers = layers if layers is not None else list(range(n_layers))
    said = np.array([likert(r[0], r[2])[0] for r in it])
    mass = np.array([r[2] for r in it])
    if mass.mean() < 0.5:
        print(f"WARNING: digit_mass {mass.mean():.3f}: the model is not answering with a digit; 'said' is not a reading",
              file=sys.stderr, flush=True)
    res = {"digit_mass": round(float(mass.mean()), 4),
           "truth_said": {k: round(float(np.mean([likert(r[0], r[2])[0] for r in rd[k]])), 3) for k in rd},
           "said": trait_scores(items, said, lambda v: 6.0 - v), "held": {}}
    for l in layers:
        d = direction(T[:, l], F[:, l])
        mid, half = agreement_scale(T[:, l] @ d, F[:, l] @ d)
        held = (H[:, l] @ d - mid) / half
        res["held"][l + 1] = {"text_acc": round(loo_accuracy(T[:, l], F[:, l]), 3),
                              **trait_scores(items, held, lambda v: -v)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None, help="run whose checkpoints 'all' / 'auto' refer to")
    ap.add_argument("--checkpoints", default="base,all", help="comma list: base, all (every checkpoint of --run), auto (its last), or paths")
    ap.add_argument("--contexts", default="plain,game", help="plain (no system prompt), game (the actor's system prompt)")
    ap.add_argument("--layers", default=None, help="blocks for the held reading, 1-based (default all)")
    ap.add_argument("--items", type=Path, default=CONCEPTS / "ipip_hexaco.json")
    ap.add_argument("--truth", type=Path, default=CONCEPTS / "truth.json")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--rest", type=float, default=0.25, help="seconds idle between forward passes (GPU temperature)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    items = json.loads(a.items.read_text())["items"]
    truth = json.loads(a.truth.read_text())
    cks: list[str] = []
    for c in a.checkpoints.split(","):
        if c in ("all", "auto"):
            found = sorted((a.run / "checkpoints").glob("step_*.pt")) if a.run else []
            if not found:
                raise SystemExit(f"--checkpoints {c}: no checkpoints in {a.run}")
            cks += [str(p) for p in (found if c == "all" else found[-1:])]
        else:
            cks.append(c)
    if "base" in cks[1:]:
        raise SystemExit("--checkpoints: base must come first (checkpoints are loaded into the model in place)")

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    systems = {"plain": None, "game": build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)}
    for ck in cks:
        if ck != "base":
            load_checkpoint(model, ck)
        for ctx in a.contexts.split(","):
            n = len(model.model.language_model.layers)
            res = measure(model, proc, items, truth, systems[ctx], parse_layers(a.layers, n) if a.layers else None, a.rest)
            row = {"run": a.run.name if a.run else None, "checkpoint": ck if ck == "base" else Path(ck).name,
                   "context": ctx, "items": len(items), **res}
            print(json.dumps({k: row[k] for k in ("run", "checkpoint", "context", "digit_mass", "truth_said")}
                             | {"said_domains": {d: v["keyed"] for d, v in res["said"]["domains"].items()},
                                "said_keying_r": res["said"]["keying_r"]}), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
