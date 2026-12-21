"""What sending LoRA adapters from the learner (P40, fp32) to the online actor (2060, fp16) costs.

    python tools/probes/lora_sync_bench.py --learner cuda:0 --actor cuda:1 [--out lora_sync.jsonl]

Shapes: the 187 adapted matrices of GameScaling-0.8B (language model + head; built on the meta device,
nothing loaded), rank 8. Measures (CUDA events / wall clock, median of --reps):
- d2h: learner adapters (fp32) -> pinned host, whole model and one layer
- shm: host -> /dev/shm -> host (the hand-off between two processes, both copies)
- h2d: pinned host -> actor, fp16 and fp32, whole model and one layer
- merge: on the actor, W += scale * (B A - B_old A_old) in fp32, rounded to fp16 (nearest, and
  stochastic: unbiased), whole model and one layer
- unmerged: the cost of keeping the adapters live in the forward pass instead: per decode token, the
  187 (x A^T) B^T pairs (CUDA graph) next to the 187 base x W^T products
- lost: share of a typical update (relative size --rel-update) that round-to-nearest fp16 loses, and
  the mean error stochastic rounding leaves (unbiased: ~0)
The learner side stays fp32 (sili_quartz/hardware.py: never half precision on the P40).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


MERGE_BLOCK = 8_000_000  # weights per merge block


def shapes(model_dir: str) -> dict[str, list[tuple[int, int]]]:
    """layer -> [(out, in)] of the adapted linears."""
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration

    from sili_quartz.rl.continual import target_linears

    cfg = AutoConfig.from_pretrained(model_dir)
    with torch.device("meta"):
        m = Qwen3_5ForConditionalGeneration(cfg)
    out = defaultdict(list)
    for n, lin in target_linears(m).items():
        if n.startswith("model.visual."):
            continue
        parts = n.split(".")
        layer = next((parts[i + 1] for i, p in enumerate(parts) if p == "layers"), "head")
        out[layer].append(tuple(lin.weight.shape))
    return dict(out)


def cuda_ms(fn, dev, reps):
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(dev)
        s.record(torch.cuda.current_stream(dev))
        fn()
        e.record(torch.cuda.current_stream(dev))
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return round(statistics.median(ts), 3)


def wall_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(ts), 3)


def stochastic_half(x32: torch.Tensor) -> torch.Tensor:
    """Round fp32 to fp16 up or down with probability by distance (unbiased)."""
    lo = x32.half()
    lo32 = lo.float()
    # the fp16 neighbour on the other side of x
    other = torch.where(x32 >= lo32, torch.nextafter(lo, torch.full_like(lo, float("inf"))),
                        torch.nextafter(lo, torch.full_like(lo, float("-inf"))))
    gap = (other.float() - lo32).abs()
    p = ((x32 - lo32).abs() / gap.clamp_min(1e-30)).clamp(0, 1)
    return torch.where(torch.rand_like(p) < p, other, lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--learner", default="cuda:0")
    ap.add_argument("--actor", default="cuda:1")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--rel-update", type=float, default=1e-4, help="update size relative to the weight")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-layers", type=int, default=0, help="smoke test: only this many layers (0 = all)")
    a = ap.parse_args()
    from sili_quartz.hardware import check_dtype, fastest_dtype

    L, A_dev = torch.device(a.learner), torch.device(a.actor)
    check_dtype(L, torch.float32)
    act_dtype = fastest_dtype(A_dev)
    sh = shapes(a.model)
    if a.max_layers:
        sh = dict(list(sh.items())[:a.max_layers])
    r, scale = a.rank, 16.0 / a.rank
    layers = list(sh)
    one = layers[len(layers) // 2]  # a middle layer
    g = torch.Generator(device="cpu").manual_seed(0)

    lora = {k: [(torch.randn(r, i, generator=g).to(L) * 0.01, torch.randn(o, r, generator=g).to(L) * 0.01)
                for o, i in sh[k]] for k in layers}
    flat_n = sum(A.numel() + B.numel() for k in layers for A, B in lora[k])
    host32 = torch.empty(flat_n, dtype=torch.float32, pin_memory=True)
    layer_n = sum(A.numel() + B.numel() for A, B in lora[one])
    row = {"learner": torch.cuda.get_device_name(L), "actor": torch.cuda.get_device_name(A_dev),
           "actor_dtype": str(act_dtype).replace("torch.", ""), "matrices": sum(len(v) for v in sh.values()),
           "layers": len(layers), "lora_params": flat_n, "lora_mb_fp32": round(flat_n * 4 / 2**20, 2),
           "layer_params": layer_n}

    def d2h(keys):
        off = 0
        for k in keys:
            for A, B in lora[k]:
                for t in (A, B):
                    host32[off:off + t.numel()].copy_(t.view(-1), non_blocking=True)
                    off += t.numel()
        torch.cuda.synchronize(L)
    row["d2h_ms_all"] = wall_ms(lambda: d2h(layers), a.reps)
    row["d2h_ms_layer"] = wall_ms(lambda: d2h([one]), a.reps)

    shm = Path("/dev/shm/lora_sync_bench.bin")
    arr = host32.numpy()

    def shm_round():
        mm = np.memmap(shm, dtype=np.float32, mode="w+", shape=arr.shape)
        mm[:] = arr
        mm.flush()
        back = np.fromfile(shm, dtype=np.float32)
        return back
    row["shm_ms_all"] = wall_ms(shm_round, a.reps)
    shm.unlink(missing_ok=True)

    dev32 = torch.empty(flat_n, dtype=torch.float32, device=A_dev)
    host16 = host32.half().pin_memory()
    dev16 = torch.empty(flat_n, dtype=torch.float16, device=A_dev)
    row["h2d_ms_all_fp32"] = cuda_ms(lambda: dev32.copy_(host32, non_blocking=True), A_dev, a.reps)
    row["h2d_ms_all_fp16"] = cuda_ms(lambda: dev16.copy_(host16, non_blocking=True), A_dev, a.reps)
    row["h2d_ms_layer_fp16"] = cuda_ms(lambda: dev16[:layer_n].copy_(host16[:layer_n], non_blocking=True), A_dev, a.reps)

    # actor weights (fp16 on the 2060) and both adapter sets there, fp32 for the merge arithmetic
    W = {k: [torch.randn(o, i, device=A_dev, dtype=act_dtype) * 0.02 for o, i in sh[k]] for k in layers}
    new = {k: [(A.to(A_dev), B.to(A_dev)) for A, B in lora[k]] for k in layers}
    old = {k: [(A.to(A_dev) * 0.9, B.to(A_dev) * 0.9) for A, B in lora[k]] for k in layers}

    def merge(keys, stochastic):
        for k in keys:
            for w, (A, B), (A0, B0) in zip(W[k], new[k], old[k]):
                step = max(1, MERGE_BLOCK // w.shape[1])  # row blocks: bounded temporaries (the head is 248k x 1024)
                for r0 in range(0, w.shape[0], step):
                    rows = slice(r0, r0 + step)
                    w32 = w[rows].float() + scale * (B[rows] @ A - B0[rows] @ A0)
                    w[rows] = stochastic_half(w32) if stochastic and w.dtype == torch.float16 else w32.to(w.dtype)
    row["merge_ms_all"] = cuda_ms(lambda: merge(layers, False), A_dev, max(3, a.reps // 2))
    row["merge_ms_layer"] = cuda_ms(lambda: merge([one], False), A_dev, a.reps)
    row["merge_ms_all_stochastic"] = cuda_ms(lambda: merge(layers, True), A_dev, max(3, a.reps // 2))
    row["merge_ms_layer_stochastic"] = cuda_ms(lambda: merge([one], True), A_dev, a.reps)

    # unmerged adapters: one decode token through every adapted matrix, base vs LoRA pairs, CUDA graphs
    xs = {(o, i): torch.randn(1, i, device=A_dev, dtype=act_dtype) for k in layers for o, i in sh[k]}
    pairs = [(xs[tuple(w.shape)], w, A.to(act_dtype), B.to(act_dtype)) for k in layers
             for w, (A, B) in zip(W[k], new[k])]

    def base():
        for x, w, _, _ in pairs:
            x @ w.t()

    def lora_only():
        for x, _, A, B in pairs:
            (x @ A.t()) @ B.t()
    for name, fn in (("base", base), ("lora", lora_only)):
        s = torch.cuda.Stream(A_dev)
        with torch.cuda.device(A_dev), torch.cuda.stream(s):
            fn()
        torch.cuda.synchronize(A_dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(A_dev), torch.cuda.graph(graph):
            fn()
        row[f"token_ms_{name}_matmuls"] = cuda_ms(graph.replay, A_dev, 20)
    row["unmerged_extra_ms_per_decision_19_tokens"] = round(19 * row["token_ms_lora_matmuls"], 2)

    # precision: an update of relative size rel on fp16 weights
    w32 = torch.randn(4_000_000, device=A_dev) * 0.02
    w16 = w32.half()
    d = w16.float() * a.rel_update * torch.randn_like(w32).sign()
    want = w16.float() + d
    nearest = (want.half().float() - w16.float())
    sto = (stochastic_half(want).float() - w16.float())
    row["rel_update"] = a.rel_update
    row["nearest_kept_share"] = round(float((nearest * d).sum() / (d * d).sum()), 4)
    row["stochastic_kept_share"] = round(float((sto * d).sum() / (d * d).sum()), 4)
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
