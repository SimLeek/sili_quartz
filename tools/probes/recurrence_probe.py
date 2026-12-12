"""Does a checkpoint carry and use state across decisions? (evaluation only, energy off)

    python tools/probes/recurrence_probe.py --run RUN --points 8 --out r.jsonl base CK1 CK2 ...

Logged decisions of RUN (frames and the actor's sampled tokens, teacher forced)
are replayed through each model exactly as the streaming actor fed them
(sili_quartz/stream_state.Replayer). At each of P points, two stretches A and
B of the log (far apart) give three streams:
  native   B[0:K+M] as recorded
  spliced  A[0:K] then B[K:K+M]: a cut that never happened
  swapped  B[0:K], then the Gated DeltaNet state replaced by the one at the
           end of A, then B[K:K+M] (inputs and KV unchanged: only the state)
Per model:
  state_frame_corr  correlation of the per-decision relative change of the
                    DeltaNet state with the frame's change (native turns).
                    ~0 = the state ignores the input.
  natural_jump      median relative state change per decision (native)
  splice_jump       state change at the cut / natural_jump (>1: the cut is noticed)
  splice_surprise   mean log-prob drop of B's logged action tokens in the M
                    turns after the cut (native - spliced; >0: the history
                    made B's actions expected, the cut made them unexpected)
  swap_kl           per turn after the swap, mean KL(native || swapped) of the
                    action-token distributions: >0 = the policy reads the state;
                    the curve's fall over M turns = how fast a state nudge decays
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import read_rows  # noqa: E402

from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import (  # noqa: E402
    MINECRAFT_KEYS, MINECRAFT_RULES, PREFILL_DIRECT, PREFILL_REASONING, THINK_AFTER_END, THINK_CLOSE, THINK_OPEN,
    USER_TEXT, action_vocab, build_system_prompt,
)
from sili_quartz.streaming.stream_state import Replayer  # noqa: E402


def frame_change(f0, f1) -> float:
    import numpy as np

    a = torch.from_numpy(np.asarray(f0.convert("L").resize((64, 36)), dtype=np.float32))
    b = torch.from_numpy(np.asarray(f1.convert("L").resize((64, 36)), dtype=np.float32))
    return float((a - b).abs().mean())


def rel_change(s0, s1) -> float:
    num = sum(float((r1 - r0).float().square().sum()) for (_, r0), (_, r1) in zip(s0, s1))
    den = sum(float(r0.float().square().sum()) for _, r0 in s0)
    return (num / max(den, 1e-12)) ** 0.5


def kl(lp_p, lp_q) -> float:
    return float((lp_p.exp() * (lp_p - lp_q)).sum(-1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="'base' or trainer checkpoint paths")
    ap.add_argument("--run", type=Path, required=True, help="a run whose log is replayed")
    ap.add_argument("--points", type=int, default=8)
    ap.add_argument("--k", type=int, default=10, help="decisions before the cut / swap")
    ap.add_argument("--m", type=int, default=6, help="decisions after it")
    ap.add_argument("--kv-turns", type=int, default=None,
                    help="as the run's actor (--kv-turns); unset = the whole KV buffer, the actor's default "
                         "(runs before 2026-12-06 used 5 turns: pass --kv-turns 5)")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    rows = read_rows(a.run / "actor.jsonl", a.run / "replay")
    span = a.k + a.m
    ok = [i for i in range(len(rows) - span) if rows[i + span - 1]["n"] - rows[i]["n"] == span - 1
          and all(rows[j].get("sampled") for j in range(i, i + span))]
    rng = random.Random(a.seed)
    points = []
    while len(points) < a.points and ok:
        ia, ib = rng.sample(ok, 2)
        if abs(ia - ib) >= 200:
            points.append((ia, ib))
    frames = {}

    def frame(i):
        if i not in frames:
            frames[i] = Image.open(a.run / "replay" / f"{rows[i]['n']:06d}.jpg").convert("RGB")
        return frames[i]

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    thinking = bool(rows[0].get("think_text"))
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    think_ids = {"open": enc(THINK_OPEN), "close": enc(THINK_CLOSE), "after_end": enc(THINK_AFTER_END),
                 "end": tok.convert_tokens_to_ids("</think>")}
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    for name in a.models:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
        if name != "base":
            load_checkpoint(model, name)
        rp = Replayer(model, proc, system, USER_TEXT, PREFILL_REASONING if thinking else PREFILL_DIRECT,
                      action_vocab(tok), kv_turns=a.kv_turns, think_ids=think_ids)
        sc, fc, jumps_nat, splice_jumps, surprise, swap_kls = [], [], [], [], [], []

        def run(idx, swap_at=None, swap_state=None):
            """Replay rows idx; returns per-turn (state change, log-probs of the logged tokens, logits)."""
            rp.reset()
            out, prev = [], None
            for t, i in enumerate(idx):
                if swap_at is not None and t == swap_at:
                    rp.set_linear_state(swap_state)
                    prev = rp.linear_state()
                lp = rp.step(rows[i], frame(i))
                st = rp.linear_state()
                ch = rel_change(prev, st) if prev is not None else None
                prev = st
                tgt = rp.target_index(rows[i])
                out.append((ch, lp.gather(1, tgt[:, None])[:, 0], lp))
            return out, prev

        for ia, ib in points:
            b_idx = list(range(ib, ib + span))
            native, _ = run(b_idx)
            spl, _ = run(list(range(ia, ia + a.k)) + b_idx[a.k:])
            _, a_state = run(list(range(ia, ia + a.k)))
            swp, _ = run(b_idx, swap_at=a.k, swap_state=a_state)
            for t in range(2, span):
                if native[t][0] is not None:
                    sc.append(native[t][0])
                    fc.append(frame_change(frame(b_idx[t - 1]), frame(b_idx[t])))
            jumps_nat += [x[0] for x in native[2:] if x[0] is not None]
            splice_jumps.append((spl[a.k][0], native[a.k][0]))
            surprise.append(sum(float(native[t][1].mean() - spl[t][1].mean()) for t in range(a.k, span)) / a.m)
            swap_kls.append([kl(native[t][2], swp[t][2]) for t in range(a.k, span)])
            del native, spl, swp, a_state
        nat = sorted(jumps_nat)[len(jumps_nat) // 2] if jumps_nat else None
        x, y = torch.tensor(sc), torch.tensor(fc)
        corr = float(torch.corrcoef(torch.stack([x, y]))[0, 1]) if len(sc) > 2 else None
        curve = [round(sum(c[t] for c in swap_kls) / len(swap_kls), 4) for t in range(a.m)] if swap_kls else []
        row = {"model": name, "run": str(a.run), "points": len(points), "k": a.k, "m": a.m, "thinking": thinking,
               "state_frame_corr": round(corr, 3) if corr is not None else None,
               "natural_jump": round(nat, 4) if nat else None,
               "splice_jump": round(sum(s for s, _ in splice_jumps) / len(splice_jumps) / nat, 3) if nat else None,
               "splice_surprise": round(sum(surprise) / len(surprise), 4) if surprise else None,
               "swap_kl": curve}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        del rp, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
