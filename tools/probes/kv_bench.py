"""Memory and latency of the streaming actor at a given KV buffer size (max_len).

    python tools/probes/kv_bench.py --max-len 16384 --frames-from RUN --out kv.jsonl   # one point
    python tools/probes/kv_bench.py --fit kv.jsonl                                     # fit the points

Question (user, 2026-12-07, PR #8): is auto_max_len's copies=3 right, or too conservative? And
what does a bigger window cost per decision (W2, at 39,936 tokens, made 1.2-1.4 decisions/s against
B1c's 2.3-2.4 at 8192)?

One point = one process: load the model as the actor does (fp16 where it is fast, fp32 on the P40;
sili_quartz/hardware.py; points measured before 2026-12-09 ran fp16 on the P40 too, grammar), build StreamingPolicy
with this max_len, and play replay frames from a run until the attention window has been full and
trimmed for --after-full turns. Reports:
- per_token: KV bytes per token of the full-attention layers (what auto_max_len divides by);
- base_reserved: torch's reserved memory after loading the model, before the policy;
- peak_reserved / peak_allocated: torch.cuda.max_memory_reserved / allocated over the run
  (reserved is what OOMs);
- reaction_s: median seconds per decision (prefill + decode) over the full-window turns;
- kv_len, window: the cache length at the end and the window it trims to.
--fit: least squares of peak_reserved on max_len per GPU: copies = slope / per_token (KV copies
held per token of buffer), and the intercept in GiB (weights, activations, everything that does
not scale with max_len); plus reaction_s per max_len.

Batch 1 only (the actor decides one frame at a time); a batched actor would need its own sweep
over (batch, max_len), with the vision prefill in the per-batch term.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))


def kv_bytes_per_token(model) -> int:
    import torch

    cfg = model.config.get_text_config()
    n_attn = sum(1 for t in cfg.layer_types if t != "linear_attention")
    return n_attn * 2 * cfg.num_key_value_heads * cfg.head_dim * torch.finfo(model.dtype).bits // 8


def fit(rows: list[dict]) -> list[dict]:
    """Per GPU: copies = slope(peak_reserved ~ max_len) / per_token; intercept in GiB."""
    out = []
    for gpu in sorted({r["gpu"] for r in rows}):
        rs = sorted((r for r in rows if r["gpu"] == gpu), key=lambda r: r["max_len"])
        if len(rs) < 2:
            continue
        x = np.array([r["max_len"] for r in rs], float)
        for key in ("peak_reserved", "peak_allocated"):
            y = np.array([r[key] for r in rs], float)
            slope, icpt = np.polyfit(x, y, 1)
            out.append({"gpu": gpu, "memory": key, "points": len(rs), "copies": round(slope / rs[0]["per_token"], 3),
                        "intercept_gib": round(icpt / 2**30, 3),
                        "max_resid_mib": round(float(np.abs(y - (slope * x + icpt)).max()) / 2**20, 1)})
        out.append({"gpu": gpu, "reaction_s": {r["max_len"]: r["reaction_s"] for r in rs}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-len", type=int)
    ap.add_argument("--frames-from", type=Path, help="run whose replay frames are played")
    ap.add_argument("--after-full", type=int, default=30, help="turns played after the window first trims")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fit", type=Path, default=None, help="fit the points in this jsonl instead of measuring")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--query-pool", type=int, default=0, help="query slots per action (0 = off; AQ runs used 2)")
    ap.add_argument("--profile", action="store_true",
                    help="also split each decision: vision tower, the rest of the prefill, decode (CUDA events)")
    a = ap.parse_args()
    if a.fit:
        for r in fit([json.loads(x) for x in a.fit.read_text().splitlines() if x.strip()]):
            print(json.dumps(r))
        return
    assert a.max_len and a.frames_from and a.out, "--max-len, --frames-from and --out are needed to measure"

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    from sili_quartz.streaming.gamescaling import (MINECRAFT_KEYS, MINECRAFT_RULES, ActionGrammar, StreamingPolicy,
                                                   build_system_prompt)

    dev = torch.device(a.device)
    proc = AutoProcessor.from_pretrained(a.model)
    from sili_quartz.hardware import fastest_dtype

    dtype = fastest_dtype(dev)  # fp16 on the 2060, fp32 on the P40 (never fp16 there)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=dtype).to(dev).eval()
    torch.cuda.synchronize(dev)
    base_reserved = torch.cuda.memory_reserved(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    pol = StreamingPolicy(model, proc, system, max_len=a.max_len, query_pool=a.query_pool)
    pol.grammar = ActionGrammar(pol.tok, pol.vocab, pol.max_new_tokens)
    vis_ms: list[float] = []
    if a.profile:
        ev: dict = {}
        vis = model.model.visual

        def pre(_m, _a):
            ev["s"] = torch.cuda.Event(enable_timing=True)
            ev["s"].record()

        def post(_m, _a, _o):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            e.synchronize()
            vis_ms.append(ev["s"].elapsed_time(e))

        vis.register_forward_pre_hook(pre)
        vis.register_forward_hook(post)
    split: list[tuple[float, float, float]] = []  # (vision s, rest of prefill s, decode s) per full-window turn
    frames = sorted((a.frames_from / "replay").glob("0*.jpg"))
    assert frames, f"no replay frames in {a.frames_from}"
    times, full_at, i = [], None, 0
    t_start = time.time()
    while full_at is None or i < full_at + a.after_full:
        frame = Image.open(frames[i % len(frames)]).convert("RGB")
        t0 = time.perf_counter()
        pol.act(frame)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        if full_at is None and pol.kv_len == pol.sink + pol.window_tokens() and i > 1:
            full_at = i
        if full_at is not None and i > full_at:
            times.append(dt)
            if a.profile:
                v = vis_ms[-1] / 1000 if vis_ms else 0.0
                split.append((v, pol.last_prefill_s - v, pol.last_decode_s))
        i += 1
        if time.time() - t_start > 3600:
            raise SystemExit(f"window never filled in an hour (kv_len {pol.kv_len}, window {pol.window_tokens()})")
    row = {"gpu": torch.cuda.get_device_name(dev), "dtype": str(dtype).replace("torch.", ""), "max_len": a.max_len, "per_token": kv_bytes_per_token(model),
           "base_reserved": base_reserved, "peak_reserved": torch.cuda.max_memory_reserved(dev),
           "peak_allocated": torch.cuda.max_memory_allocated(dev), "turns": i, "full_at": full_at,
           "per_turn": pol.per_turn, "kv_len": pol.kv_len, "window": pol.window_tokens(),
           "reaction_s": round(statistics.median(times), 4), "reaction_p90": round(sorted(times)[int(0.9 * len(times))], 4),
           "query_pool": a.query_pool,
           **({"vision_s": round(statistics.median(x[0] for x in split), 4),
               "prefill_rest_s": round(statistics.median(x[1] for x in split), 4),
               "decode_s": round(statistics.median(x[2] for x in split), 4)} if split else {})}
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
