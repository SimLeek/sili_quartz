"""How much of a merger's input (and of the pixels) its merged tokens keep: linear reconstruction, no task.

    python tools/probes/retained_info.py --ckpt A.pt [--ckpt B.pt ...] --data ~/datasets/ucf101/prep_64_10fps
        [--train-clips 1000] [--test-clips 500] [--out retained.json]

Per merged token (one 2 x 2-patch region of one window of 2 frames), from its 192 numbers z, a linear map
(ridge, fitted on training clips' tokens, z standardized) to:
- "input": the merger's input, the 4 patches' last-block outputs (4 x width); comparable between mergers on
  the same frozen blocks;
- "pixels": the region's pixels in both frames (2 x 3 x 16 x 16), the same target for every model; mostly
  smooth, so a plain downsample already gets most of it. Two parts of it a downsample cannot keep:
- "detail": those pixels minus their 8 x 8 blur (each 2 x 2 block's mean), per frame;
- "change": the newest frame minus the one before (3 x 16 x 16), the motion in the window.
Scored on held-out clips' tokens as R^2 two ways: raw (1 - total squared error / total variance: the big
directions dominate) and standardized (each target number scaled to unit variance, R^2 averaged: every
number counts the same). Controls in the same table: "pixels 192" (the region's newest frame pooled to
8 x 8 x 3, its own 192 numbers, pixels target only) and an untrained encoder (--untrained).
Checkpoints from examples/merger_pretrain.py --merger-input mlp: z is that merger's output and "input" its
input (every block's MLP hidden units, 4 patches); that input is large, so its R^2 is over a fixed random
2048 of its numbers. A checkpoint that fails to load or run is recorded with its error and skipped.
Energy is off.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from sili_quartz.vision.column_encoder import ColumnEncoder, EncoderSpec  # noqa: E402
from sili_quartz.vision.video_data import VideoSplit  # noqa: E402


def region_pixels(clips: torch.Tensor, spec: EncoderSpec) -> torch.Tensor:
    """(B, L, 3, H, W) -> (B * windows * tokens, temporal * 3 * r * r), tokens row-major over the merged grid."""
    b, l = clips.shape[:2]
    r, g = spec.patch * spec.merge, spec.grid // spec.merge
    wins = torch.stack([clips[:, i:i + spec.temporal] for i in range(l - spec.temporal + 1)], 1)  # B, W, T, 3, H, W
    x = wins.reshape(*wins.shape[:4], g, r, g, r).permute(0, 1, 4, 6, 2, 3, 5, 7)  # B, W, gy, gx, T, 3, r, r
    return x.reshape(-1, spec.temporal * 3 * r * r)


def targets(p: torch.Tensor, spec: EncoderSpec) -> dict:
    """Region pixels (tokens, T * 3 * r * r) -> {"pixels", "detail", "change"}."""
    r = spec.patch * spec.merge
    f = p.reshape(-1, spec.temporal, 3, r, r)
    blur = F.interpolate(F.avg_pool2d(f.flatten(0, 1), 2), scale_factor=2, mode="nearest").reshape(f.shape)
    return {"pixels": p, "detail": (f - blur).reshape(len(p), -1), "change": (f[:, -1] - f[:, -2]).reshape(len(p), -1)}


def ridge_r2(ztr, ytr, zte, yte, lam: float = 1e-3) -> dict:
    mu, sd = ztr.mean(0), ztr.std(0) + 1e-6
    ztr, zte = (ztr - mu) / sd, (zte - mu) / sd
    ztr = torch.cat([ztr, torch.ones(len(ztr), 1, dtype=ztr.dtype, device=ztr.device)], 1)
    zte = torch.cat([zte, torch.ones(len(zte), 1, dtype=zte.dtype, device=zte.device)], 1)
    g = ztr.T @ ztr
    w = torch.linalg.solve(g + lam * len(ztr) * torch.eye(len(g), dtype=g.dtype, device=g.device), ztr.T @ ytr)
    err = yte - zte @ w
    var = yte - ytr.mean(0)
    raw = 1 - err.pow(2).sum() / var.pow(2).sum()
    per = 1 - err.pow(2).mean(0) / ((yte - yte.mean(0)).pow(2).mean(0) + 1e-12)
    keep = (yte - yte.mean(0)).pow(2).mean(0) > 1e-10  # constant target numbers have no R^2
    return {"raw": round(float(raw), 4), "standardized": round(float(per[keep].mean()), 4)}


MAX_INPUT = 4096  # larger merger inputs: R^2 over a fixed random 2048 of their numbers


@torch.no_grad()
def tokens(enc: ColumnEncoder, clips_list, unit: bool, mlp_merger=None):
    """Merged tokens, merger inputs (4 patches concatenated), region pixels; all clips. mlp_merger: a merger on
    every block's MLP hidden units (examples/merger_pretrain.py --merger-input mlp) instead of the encoder's."""
    x_in, hidden = [], []
    hooks = [enc.model.merger.register_forward_pre_hook(lambda _m, a: x_in.append(a[0]))]
    if mlp_merger is not None:
        hooks += [b.mlp.act_fn.register_forward_hook(lambda _m, _i, o: hidden.append(o)) for b in enc.model.blocks]
    zs, xs, ps = [], [], []
    cols = None
    for clips in clips_list:
        c = (clips + 1) / 2 if unit else clips
        x_in.clear()
        hidden.clear()
        z, _ = enc(c)
        if mlp_merger is not None:
            x = torch.cat(hidden, -1)
            z = mlp_merger(x)
        else:
            x = x_in[-1]
        x = x.reshape(len(z), -1)
        if x.shape[1] > MAX_INPUT:
            if cols is None:
                cols = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(0))[:2048].to(x.device)
            x = x[:, cols]
        zs.append(z.double())
        xs.append(x.double())
        ps.append(region_pixels(c, enc.spec).double())
    for h in hooks:
        h.remove()
    return torch.cat(zs), torch.cat(xs), torch.cat(ps)


def load(ck: Path):
    """(encoder, unit pixels, mlp merger or None, info) from a checkpoint."""
    c = torch.load(ck, map_location="cpu")
    enc = ColumnEncoder(EncoderSpec(**c["spec"]), c["init"], energy=False)
    enc.model.load_state_dict({k: v for k, v in c["state"].items() if ".act_fn.fc." not in k})
    mm = None
    if "mlp_merger" in c:
        from merger_pretrain import MlpMerger
        s = enc.spec
        mm = MlpMerger(s.depth * s.mlp, s.merge, s.width * s.merge ** 2, s.out)
        mm.load_state_dict(c["mlp_merger"])
        mm.eval()
    info = {k: c.get(k) for k in ("step", "column_from", "energy_target", "no_task_loss",
                                  "merger_objective", "merger_input", "merger_base") if c.get(k) is not None}
    info["pixel_range"] = c.get("pixels", "signed")
    return enc, c.get("pixels", "signed") == "unit", mm, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, action="append", default=[])
    ap.add_argument("--untrained", action="store_true", help="also an untrained (random) encoder, 0..1 pixels")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--train-clips", type=int, default=1000)
    ap.add_argument("--test-clips", type=int, default=500)
    ap.add_argument("--length", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    train = VideoSplit(a.data / f"train{a.split}.u8", a.data / f"train{a.split}.json")
    test = VideoSplit(a.data / f"test{a.split}.u8", a.data / f"test{a.split}.json")
    rtr, rte = np.random.default_rng(0), np.random.default_rng(1)
    tr = [train.sample(50, a.length, rtr, a.device) for _ in range(a.train_clips // 50)]
    te = [test.sample(50, a.length, rte, a.device) for _ in range(a.test_clips // 50)]
    rows = []

    def emit(row):
        rows.append(row)
        print(json.dumps(row), flush=True)
        if a.out:
            a.out.write_text(json.dumps(rows, indent=1))

    # pixels control: the region's newest frame pooled to 8 x 8 x 3 (192 numbers) -> both frames' pixels (0..1)
    spec = EncoderSpec()
    r = spec.patch * spec.merge
    ptr = torch.cat([region_pixels((c + 1) / 2, spec).double() for c in tr])
    pte = torch.cat([region_pixels((c + 1) / 2, spec).double() for c in te])
    pool = lambda p: F.avg_pool2d(p.reshape(-1, spec.temporal, 3, r, r)[:, -1], 2).reshape(len(p), -1)
    ttr, tte = targets(ptr, spec), targets(pte, spec)
    emit({"features": "pixels 192 (newest frame, 8 x 8 x 3)",
          **{k: ridge_r2(pool(ptr), ttr[k], pool(pte), tte[k]) for k in ttr}})
    del ttr, tte
    del ptr, pte
    todo = [(str(ck), ck) for ck in a.ckpt] + ([("untrained random", None)] if a.untrained else [])
    for name, ck in todo:
        try:
            if ck is None:
                enc, unit, mm, info = ColumnEncoder(EncoderSpec(), "random", seed=1, energy=False), True, None, {}
            else:
                enc, unit, mm, info = load(ck)
            enc = enc.to(a.device).eval()
            mm = mm.to(a.device) if mm is not None else None
            ztr, xtr, ptr = tokens(enc, tr, unit, mm)
            zte, xte, pte = tokens(enc, te, unit, mm)
            emit({"features": name, **info, "tokens_fit": len(ztr), "tokens_scored": len(zte),
                  "input_numbers": xtr.shape[1], "input": ridge_r2(ztr, xtr, zte, xte),
                  **{k: ridge_r2(ztr, v, zte, w) for (k, v), w in
                     zip(targets(ptr, enc.spec).items(), targets(pte, enc.spec).values())}})
            del ztr, xtr, ptr, zte, xte, pte, enc, mm
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001  record and go on
            emit({"features": name, "error": f"{type(e).__name__}: {e}"[:300]})


if __name__ == "__main__":
    main()
