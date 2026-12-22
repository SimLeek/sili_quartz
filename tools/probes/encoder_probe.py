"""Does a column-trained image encoder give later parts of a model useful information?

    python tools/probes/encoder_probe.py --ckpt RUN.pt [--ckpt RUN2.pt ...] [--untrained random,zero]
        --data ~/datasets/ucf101/prep_64_10fps [--clips 3000] [--out probe.json]

Per encoder (each checkpoint, plus untrained baselines of the same spec):

1. Linear readout: UCF101 action class (101 classes, chance 1%) from the frozen encoder's merged tokens,
   averaged over a clip's positions and windows (8 frames from the clip's middle), a softmax regression
   fitted on --clips training clips and scored on the test split. Baseline row "pixels": the same readout from
   the clip's frames average-pooled to 8 x 8 x 3.
   --layout adds the same readout from matched summaries, so the pixels' advantage of keeping where things
   are can be told apart (192 vs 192, 3072 vs 3072 numbers):
   - no layout on either side: "pixels, no layout" = each frame's 16 x 16 regions (one merged token's area)
     pooled to 8 x 8 x 3 and averaged over regions and frames, against the mean merged token (as in 1);
   - layout on both sides: "merged, layout" = the 16 merged tokens of a window kept in place (averaged over
     windows only, 16 x 192) against "pixels, layout" = the frames pooled to 32 x 32 x 3.
2. Orientation selectivity of the first block's MLP neurons: responses to sinusoidal gratings (8 orientations,
   3 spatial frequencies, 4 phases, static over the window), each neuron's mean response per orientation
   (best frequency), OSI = |sum r(theta) e^{2 i theta}| / sum r(theta). Reports the median OSI and the share of
   active neurons with OSI > 0.3 (edge-orientation detectors).
Energy is off during the probe (eval mode, no forcing).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sili_quartz.vision.column_encoder import ColumnEncoder, EncoderSpec  # noqa: E402
from sili_quartz.vision.video_data import VideoSplit  # noqa: E402


def load(ckpt: Path | None, init: str, device) -> ColumnEncoder:
    if ckpt is None:
        enc = ColumnEncoder(EncoderSpec(), init, seed=1, energy=False)
    else:
        c = torch.load(ckpt, map_location="cpu")
        enc = ColumnEncoder(EncoderSpec(**c["spec"]), c["init"], energy=False)
        state = {k: v for k, v in c["state"].items() if ".act_fn.fc." not in k}  # older checkpoints duplicated fc1
        enc.model.load_state_dict(state)
    enc.pixels = "signed" if ckpt is None else c.get("pixels", "signed")  # what it was trained on
    return enc.to(device).eval()


def clip_frames(split: VideoSplit, idx: list[int], length: int) -> np.ndarray:
    out = np.empty((len(idx), length, split.size, split.size, 3), np.uint8)
    for k, i in enumerate(idx):
        c = split.clips[i]
        s = c["start"] + max(0, (c["n"] - length) // 2)
        n = min(length, c["n"])
        out[k, :n] = split.frames[s:s + n]
        out[k, n:] = out[k, n - 1]
    return out


@torch.no_grad()
def features(enc: ColumnEncoder, frames: np.ndarray, device, batch: int = 32, source: str = "merged",
             layout: bool = False) -> torch.Tensor:
    """Per clip, the mean over tokens and windows of: "merged" the merged tokens (what a later model reads);
    "mlp" every block's MLP hidden units after the GELU, concatenated (depth x mlp; the MLP column neurons)."""
    s = enc.spec
    feats = []
    hidden = []
    hooks = ([b.mlp.act_fn.register_forward_hook(lambda _m, _i, out: hidden.append(out)) for b in enc.model.blocks]
             if source == "mlp" else [])
    for i in range(0, len(frames), batch):
        x = torch.from_numpy(frames[i:i + batch]).to(device).permute(0, 1, 4, 2, 3).float()
        x = x / 255 if enc.pixels == "unit" else x / 127.5 - 1.0
        hidden.clear()
        merged, _ = enc(x)
        if source == "mlp":
            feats.append(torch.cat([h.reshape(x.shape[0], -1, h.shape[-1]).mean(1) for h in hidden], -1).cpu())
        else:
            per = (enc.spec.grid // enc.spec.merge) ** 2  # merged tokens per window
            m = merged.reshape(x.shape[0], -1, per, merged.shape[-1])  # (clips, windows, tokens, out)
            feats.append((m.mean(1).flatten(1) if layout else m.flatten(1, 2).mean(1)).cpu())
    for h in hooks:
        h.remove()
    return torch.cat(feats)


def pixel_features(frames: np.ndarray, mode: str = "frame8") -> torch.Tensor:
    """frame8: each frame pooled to 8 x 8 x 3 (layout kept, 192); grid32: to 32 x 32 x 3 (layout kept, 3072);
    no_layout: each 16 x 16 region pooled to 8 x 8 x 3, averaged over regions (192). All averaged over frames."""
    x = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
    n, length = x.shape[:2]
    x = x.flatten(0, 1)
    if mode == "no_layout":
        r = x.unfold(2, 16, 16).unfold(3, 16, 16)  # (n*l, 3, 4, 4, 16, 16)
        r = F.avg_pool2d(r.permute(0, 2, 3, 1, 4, 5).reshape(-1, 3, 16, 16), 2)  # (n*l*16, 3, 8, 8)
        return r.reshape(n, -1, 192).mean(1)
    side = {"frame8": 8, "grid32": 32}[mode]
    return F.adaptive_avg_pool2d(x, side).reshape(n, length, -1).mean(1)


def readout(xtr: torch.Tensor, ytr: torch.Tensor, xte: torch.Tensor, yte: torch.Tensor, device) -> float:
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = ((xtr - mu) / sd).to(device), ((xte - mu) / sd).to(device)
    ytr, yte = ytr.to(device), yte.to(device)
    lin = torch.nn.Linear(xtr.shape[1], 101).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(500):
        loss = F.cross_entropy(lin(xtr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return float((lin(xte).argmax(-1) == yte).float().mean())


@torch.no_grad()
def orientation(enc: ColumnEncoder, device) -> dict:
    s = enc.spec
    acts = []
    hook = enc.model.blocks[0].mlp.linear_fc1.register_forward_hook(
        lambda _m, _i, out: acts.append(F.gelu(out, approximate="tanh")))
    yy, xx = torch.meshgrid(torch.arange(s.frame, dtype=torch.float32), torch.arange(s.frame, dtype=torch.float32),
                            indexing="ij")
    thetas = [k * math.pi / 8 for k in range(8)]
    resp = torch.zeros(8, 3, enc.model.blocks[0].mlp.linear_fc1.out_features)
    for a, th in enumerate(thetas):
        for f, period in enumerate((4.0, 8.0, 16.0)):
            for ph in range(4):
                g = torch.cos(2 * math.pi * (xx * math.cos(th) + yy * math.sin(th)) / period + ph * math.pi / 2)
                clip = g.expand(3, -1, -1)[None, None].expand(1, s.temporal + 1, 3, -1, -1).to(device) * 0.8
                if enc.pixels == "unit":  # the same grating in the range the encoder was trained on
                    clip = (clip + 1) / 2
                acts.clear()
                enc(clip)
                resp[a, f] += acts[0].abs().mean(0).cpu() / 4
    hook.remove()
    r = resp.max(1).values  # (8, n): best frequency per orientation
    z = torch.tensor([complex(math.cos(2 * t), math.sin(2 * t)) for t in thetas])
    osi = (r.to(torch.complex64) * z[:, None]).sum(0).abs() / (r.sum(0) + 1e-8)
    active = r.mean(0) > 1e-4
    o = osi[active]
    return {"active": int(active.sum()), "of": int(active.numel()),
            "osi_median": round(float(o.median()), 3) if o.numel() else None,
            "osi_gt_0.3": round(float((o > 0.3).float().mean()), 3) if o.numel() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, action="append", default=[])
    ap.add_argument("--untrained", default="random,zero")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--clips", type=int, default=3000)
    ap.add_argument("--length", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--features", choices=("merged", "mlp"), default="merged",
                    help="read out the merged tokens, or every block's MLP hidden units (see features)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layout", action="store_true", help="also the layout-matched readouts (see the docstring)")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    train = VideoSplit(a.data / f"train{a.split}.u8", a.data / f"train{a.split}.json")
    test = VideoSplit(a.data / f"test{a.split}.u8", a.data / f"test{a.split}.json")
    itr = rng.choice(len(train.clips), min(a.clips, len(train.clips)), replace=False).tolist()
    ite = rng.choice(len(test.clips), min(a.clips // 2, len(test.clips)), replace=False).tolist()
    ftr, fte = clip_frames(train, itr, a.length), clip_frames(test, ite, a.length)
    ytr = torch.tensor([train.clips[i]["cls"] for i in itr])
    yte = torch.tensor([test.clips[i]["cls"] for i in ite])
    rows = [{"encoder": "pixels 8x8x3", "readout": round(readout(pixel_features(ftr), ytr, pixel_features(fte), yte,
                                                                       a.device), 4)}]
    print(json.dumps(rows[-1]), flush=True)
    if a.layout:
        for mode, label in (("no_layout", "pixels, no layout"), ("grid32", "pixels, layout")):
            rows.append({"encoder": label, "readout": round(readout(pixel_features(ftr, mode), ytr,
                                                                     pixel_features(fte, mode), yte, a.device), 4)})
            print(json.dumps(rows[-1]), flush=True)
    encs = [(str(c), load(c, "", a.device)) for c in a.ckpt]
    encs += [(f"untrained {i}", load(None, i, a.device)) for i in a.untrained.split(",") if i]
    for name, enc in encs:
        acc = readout(features(enc, ftr, a.device, source=a.features), ytr,
                      features(enc, fte, a.device, source=a.features), yte, a.device)
        extra = {}
        if a.layout and a.features == "merged":
            extra["readout_layout"] = round(readout(features(enc, ftr, a.device, layout=True), ytr,
                                                    features(enc, fte, a.device, layout=True), yte, a.device), 4)
        rows.append({"encoder": name, "readout": round(acc, 4), **extra, **orientation(enc, a.device)})
        print(json.dumps(rows[-1]), flush=True)
    if a.out:
        a.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
