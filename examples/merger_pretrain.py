"""Train only the merger (the down-projection to merged tokens) of a column-encoder checkpoint, blocks frozen.

    python examples/merger_pretrain.py --base RUN.pt [--objective jepa_vicreg|none|jepa|vicreg|vae] --out M.jsonl
        --save M.pt --data ~/datasets/ucf101/prep_64_10fps [--merger-input residual|mlp] [--steps 10000]
        [--batch 16] [--lr 3e-4] [--readout-clips 3000]

For blocks trained without a task (energy alone), nothing else trains the merger. Each objective acts on the
merged tokens z_t of consecutive windows t (one window = one frame pair; tokens per window = merged patches):
- jepa: a predictor maps z_t to the next window's merged tokens from a target merger, an exponential moving
  average of the merger (stop-gradient; BYOL / I-JEPA style): predict your own next input in the compressed
  space. The EMA and the predictor are what keep it from collapsing.
- vicreg: VICReg with consecutive windows as the pair: z_t and z_{t+1} agree (invariance), every dimension
  keeps a spread across tokens (variance), dimensions decorrelate (covariance). Weights 25 / 25 / 1.
- jepa_vicreg: the predictor maps z_t to z_{t+1} (no EMA, both sides trained) with VICReg's variance and
  covariance terms on z against collapse. Weights 25 / 25 / 1.
- vae: the merged token is a Gaussian's mean; a sample (mean + std * noise, log variance from a linear head
  on the mean) is decoded linearly back to the merger's input (the 2 x 2 patches' last-block outputs, each
  layer-normalised without a trainable scale);
  reconstruction error + beta x KL to N(0, 1), both means over dimensions.
- none: no training (with --merger-input mlp: a randomly initialised merger, the control).

--merger-input: what the merger reads per patch. residual: the last block's output (the encoder's own
merger, trained further). mlp: a new merger (layer norm per patch, then Linear, GELU, Linear, the same shape
as the encoder's) on every block's MLP hidden units after the GELU, concatenated (depth x mlp per patch: the
MLP column neurons, the features whose class readout beat the merged tokens').

Energy is off (the blocks are frozen; the merger trains on its objective alone). The saved checkpoint has the
base's format with the new merger, for tools/probes/encoder_probe.py.

Shown (unless --silent) every --show-every steps in the shared displayarray window (press p there to pack
the streams), one stream per run: 4 held-out clips, one row each, played window by window; per row the input
frame, then all of each merged token's numbers for the base's own merger and for this merger (out = values x
neurons: each token drawn as its (3, out_px, out_px) values, each value a square of its neurons; colours scaled by the set's 1st-99th percentile, the base's once, the merger's per batch),
then this merger's tokens coloured by their first 3 principal components (similar tokens, similar colours;
refit per batch, signs kept from the previous fit).

Logged every --log-every steps: the objective's parts, and on held-out clips the merged tokens' mean per-
dimension spread and their participation ratio (effective number of dimensions used, 1 = collapsed).
At the end (--readout-clips > 0): the action-class readout of the merged tokens as in
tools/probes/encoder_probe.py (same clips, mean over tokens and windows, linear classifier); with objective
none also the base's own merged tokens and its MLP hidden units, on the same clips.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))

from sili_quartz.vision.column_encoder import ColumnEncoder, EncoderSpec  # noqa: E402
from sili_quartz.vision.video_data import VideoSplit  # noqa: E402
from encoder_probe import clip_frames, readout  # noqa: E402


class MlpMerger(nn.Module):
    """The encoder merger's shape on other inputs: rows are patches (merge^2 consecutive rows = one merged
    token), each layer-normalised, then merge^2 x per-patch -> hidden -> out."""

    def __init__(self, per_patch: int, merge: int, hidden: int, out: int):
        super().__init__()
        self.k = merge * merge
        self.norm = nn.LayerNorm(per_patch)
        self.fc1, self.fc2 = nn.Linear(self.k * per_patch, hidden), nn.Linear(hidden, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x).reshape(-1, self.k * x.shape[-1]))))


def variance_term(z: torch.Tensor) -> torch.Tensor:
    std = (z.var(0) + 1e-4).sqrt()
    return F.relu(1.0 - std).mean()


def covariance_term(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(0)
    c = (z.T @ z) / (len(z) - 1)
    off = c - torch.diag(torch.diag(c))
    return off.pow(2).sum() / z.shape[1]


def participation_ratio(z: torch.Tensor) -> float:
    ev = torch.linalg.eigvalsh(torch.cov(z.T.double())).clamp_min(0)
    return float(ev.sum() ** 2 / (ev.pow(2).sum() + 1e-30))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True, help="column-encoder checkpoint (blocks kept frozen)")
    ap.add_argument("--objective", choices=("none", "jepa", "vicreg", "jepa_vicreg", "vae"),
                    default="jepa_vicreg",
                    help="default jepa_vicreg: keeps the most motion (docs/results/2026-12-22-merged-token-information.md)")
    ap.add_argument("--merger-input", choices=("residual", "mlp"), default="residual")
    ap.add_argument("--readout-clips", type=int, default=3000, help="0: no readout at the end")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--length", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema", type=float, default=0.996, help="jepa: the target merger's moving-average rate")
    ap.add_argument("--beta", type=float, default=0.1, help="vae: the KL's weight")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--silent", action="store_true", help="no display")
    ap.add_argument("--show-every", type=int, default=100)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    c = torch.load(a.base, map_location="cpu")
    spec = EncoderSpec(**c["spec"])
    enc = ColumnEncoder(spec, c["init"], energy=False, column_from=c.get("column_from", "blocks"),
                        input_member=c.get("input_member", True))
    enc.model.load_state_dict(c["state"])
    enc = enc.to(a.device)
    unit = c.get("pixels", "signed") == "unit"
    for p in enc.model.parameters():
        p.requires_grad_(False)
    mlp_in = a.merger_input == "mlp"
    per_patch = spec.depth * spec.mlp if mlp_in else spec.width
    merger = (MlpMerger(per_patch, spec.merge, spec.width * spec.merge ** 2, spec.out).to(a.device) if mlp_in
              else enc.model.merger)
    for p in merger.parameters():
        p.requires_grad_(True)
    out = spec.out
    extra = nn.ModuleDict()
    if a.objective in ("jepa", "jepa_vicreg"):
        extra["pred"] = nn.Sequential(nn.Linear(out, 2 * out), nn.GELU(), nn.Linear(2 * out, out))
    if a.objective == "vae":
        extra["logvar"] = nn.Linear(out, out)
        extra["dec"] = nn.Linear(out, per_patch * spec.merge ** 2)
    extra = extra.to(a.device)
    target = copy.deepcopy(merger).requires_grad_(False) if a.objective == "jepa" else None
    params = list(merger.parameters()) + list(extra.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    x_in: list[torch.Tensor] = []  # the encoder merger's input, per forward
    enc.model.merger.register_forward_pre_hook(lambda _m, args: x_in.append(args[0]))
    hidden: list[torch.Tensor] = []  # every block's MLP hidden units, per forward
    for blk in enc.model.blocks:
        blk.mlp.act_fn.register_forward_hook(lambda _m, _i, o: hidden.append(o))

    train = VideoSplit(a.data / f"train{a.split}.u8", a.data / f"train{a.split}.json")
    test = VideoSplit(a.data / f"test{a.split}.u8", a.data / f"test{a.split}.json")
    rng, eval_rng = np.random.default_rng(a.seed), np.random.default_rng(12345)

    def draw(split, r, n):
        x = split.sample(n, a.length, r, a.device)
        return (x + 1) / 2 if unit else x

    eval_clips = [draw(test, eval_rng, 16) for _ in range(4)]
    m_tok = (spec.grid // spec.merge) ** 2

    def merged_of(clips, own: bool = False):
        """(B, windows, tokens, out) merged tokens and the merger's input (B, windows, tokens, 4 x per patch).
        own: the encoder's own merged tokens (the base, whatever --merger-input)."""
        x_in.clear()
        hidden.clear()
        z, _ = enc(clips)
        b, windows = clips.shape[0], clips.shape[1] - spec.temporal + 1
        if mlp_in:
            x = torch.cat(hidden, -1)
            z = z if own else merger(x)
        else:
            x = x_in[-1]
        return z.reshape(b, windows, m_tok, out), x.reshape(b, windows, m_tok, -1)

    shown, show_clips, base_raw, basis = None, None, None, [None]
    if not a.silent:
        from displayarray import StreamDisplay  # moderngl branch; needs a display
        try:
            shown = StreamDisplay(a.out.stem, shared=True)
        except TypeError:
            shown = StreamDisplay(a.out.stem)
        show_clips = test.sample(4, 21, np.random.default_rng(7), a.device)
        show_clips = (show_clips + 1) / 2 if unit else show_clips
    g = spec.grid // spec.merge

    def pca_image(z, prev=None):
        """(B, W, tokens, out) -> (B, W, g, g, 3) uint8 by the first 3 principal components; the basis."""
        f = z.reshape(-1, z.shape[-1]).float()
        mu = f.mean(0)
        _, _, v = torch.linalg.svd(f - mu, full_matrices=False)
        v = v[:3]
        if prev is not None:
            v = v * torch.sign((v * prev).sum(1, keepdim=True) + 1e-12)
        sc = (f - mu) @ v.T
        lo, hi = torch.quantile(sc, 0.02, 0), torch.quantile(sc, 0.98, 0)
        img = ((sc - lo) / (hi - lo + 1e-9)).clamp(0, 1) * 255
        return img.reshape(*z.shape[:2], g, g, 3).to(torch.uint8).cpu().numpy(), v

    n_per = spec.out // spec.values
    side = int(round(n_per ** 0.5))
    assert side * side == n_per, "raw view: neurons per value must be a square"

    def raw_image(z, lo=None, hi=None):
        """(B, W, tokens, out) -> (B, W, g * side * out_px, same, 3) uint8: every number of every token."""
        b, w = z.shape[:2]
        p = spec.out_px
        x = z.reshape(b, w, g, g, 3, p, p, side, side).float()  # value-major: (3, p, p) values x neurons
        if lo is None:
            f = x.flatten()[:: max(1, x.numel() // 200_000)]
            lo, hi = torch.quantile(f, 0.01), torch.quantile(f, 0.99)
        x = ((x - lo) / (hi - lo + 1e-9)).clamp(0, 1) * 255
        # (b, w, token row, pixel row, neuron row, token col, pixel col, neuron col, rgb): each pixel a
        # side x side block of its neurons, so a token reads as one picture
        x = x.permute(0, 1, 2, 5, 7, 3, 6, 8, 4).reshape(b, w, g * side * p, g * side * p, 3)
        return x.to(torch.uint8).cpu().numpy(), lo, hi

    def panels(merger_img, merger_raw):
        b, w = merger_img.shape[:2]
        cell = spec.frame
        frames = []
        up = lambda im: np.kron(im, np.ones((cell // im.shape[0], cell // im.shape[1], 1), np.uint8))
        clip_u8 = ((show_clips if unit else (show_clips + 1) / 2).clamp(0, 1) * 255).to(torch.uint8)
        clip_u8 = clip_u8.permute(0, 1, 3, 4, 2).cpu().numpy()
        for t in range(w):
            rows = []
            for i in range(b):
                sep = np.full((cell, 4, 3), 255, np.uint8)
                rows.append(np.concatenate([clip_u8[i, t + spec.temporal - 1], sep, up(base_raw[i, t]), sep,
                                            up(merger_raw[i, t]), sep, up(merger_img[i, t])], 1))
                rows.append(np.full((4, rows[-1].shape[1], 3), 255, np.uint8))
            f = np.concatenate(rows[:-1], 0)[..., ::-1]  # RGB -> BGR
            frames.append(np.kron(f, np.ones((2, 2, 1), np.uint8)))
        return frames

    def show(step):
        if shown is None or shown.exited():
            return
        merger.eval()
        with torch.no_grad():
            z, _ = merged_of(show_clips)
        img, basis[0] = pca_image(z, basis[0])
        shown.send(panels(img, raw_image(z)[0]))

    if shown is not None:
        with torch.no_grad():
            base_raw = raw_image(merged_of(show_clips, own=True)[0])[0]
        show(0)
    log = open(a.out, "w")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n")
    t0 = time.time()
    step = 0
    for step in range(1, (0 if a.objective == "none" else a.steps) + 1):
        merger.train()
        z, x = merged_of(draw(train, rng, a.batch))
        parts = {}
        if a.objective == "jepa":
            with torch.no_grad():
                tz = target(x[:, 1:].reshape(-1, per_patch)).reshape(-1, out)
            pz = extra["pred"](z[:, :-1].reshape(-1, out))
            parts["pred"] = F.mse_loss(pz, tz)
            loss = parts["pred"]
        elif a.objective == "vicreg":
            za, zb = z[:, :-1].reshape(-1, out), z[:, 1:].reshape(-1, out)
            parts["inv"] = F.mse_loss(za, zb)
            parts["var"] = variance_term(za) + variance_term(zb)
            parts["cov"] = covariance_term(za) + covariance_term(zb)
            loss = 25 * parts["inv"] + 25 * parts["var"] + parts["cov"]
        elif a.objective == "jepa_vicreg":
            zf = z.reshape(-1, out)
            parts["pred"] = F.mse_loss(extra["pred"](z[:, :-1].reshape(-1, out)), z[:, 1:].reshape(-1, out))
            parts["var"] = variance_term(zf)
            parts["cov"] = covariance_term(zf)
            loss = 25 * parts["pred"] + 25 * parts["var"] + parts["cov"]
        else:  # vae
            mu = z.reshape(-1, out)
            logvar = extra["logvar"](mu).clamp(-10, 10)
            zs = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
            # the input per patch layer-normalised without a trainable scale (the residual stream's raw scale is
            # large and varies by block; the merger's own norm could shrink the target)
            xt = F.layer_norm(x.reshape(-1, per_patch), (per_patch,)).reshape(-1, x.shape[-1])
            parts["recon"] = F.mse_loss(extra["dec"](zs), xt)
            parts["kl"] = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean()
            loss = parts["recon"] + a.beta * parts["kl"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % a.show_every == 0:
            show(step)
        if target is not None:
            with torch.no_grad():
                for pt, pm in zip(target.parameters(), merger.parameters()):
                    pt.mul_(a.ema).add_(pm, alpha=1 - a.ema)
        if step % a.log_every == 0 or step == 1:
            merger.eval()
            with torch.no_grad():
                ze = torch.cat([merged_of(ec)[0].reshape(-1, out) for ec in eval_clips])
            row = {"step": step, "t": round(time.time() - t0, 1), "loss": round(float(loss), 5),
                   **{k: round(float(v), 5) for k, v in parts.items()},
                   "eval_spread": round(float(ze.std(0).mean()), 4),
                   "eval_participation": round(participation_ratio(ze), 2)}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            if not np.isfinite(float(loss)):
                break
    if a.readout_clips:
        merger.eval()
        prng = np.random.default_rng(0)  # the probe's clip choice
        itr = prng.choice(len(train.clips), min(a.readout_clips, len(train.clips)), replace=False).tolist()
        ite = prng.choice(len(test.clips), min(a.readout_clips // 2, len(test.clips)), replace=False).tolist()
        ftr, fte = clip_frames(train, itr, 8), clip_frames(test, ite, 8)
        ytr = torch.tensor([train.clips[i]["cls"] for i in itr])
        yte = torch.tensor([test.clips[i]["cls"] for i in ite])

        @torch.no_grad()
        def feats(frames, what):
            fs = []
            for i in range(0, len(frames), 32):
                x = torch.from_numpy(frames[i:i + 32]).to(a.device).permute(0, 1, 4, 2, 3).float()
                x = x / 255 if unit else x / 127.5 - 1.0
                z, xi = merged_of(x, own=what == "base")
                f = xi.reshape(*xi.shape[:3], spec.merge ** 2, -1).mean(3) if what == "input" else z
                fs.append(f.flatten(1, 2).mean(1).cpu())
            return torch.cat(fs)

        whats = ["merger"] + (["base", "input"] if a.objective == "none" else [])
        row = {"step": step, "readout": {}}
        for w in whats:
            row["readout"][{"merger": "merged tokens", "base": "base merged tokens",
                            "input": f"merger input ({a.merger_input})"}[w]] = round(
                readout(feats(ftr, w), ytr, feats(fte, w), yte, a.device), 4)
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)
    if shown is not None:
        shown.end()
    if a.save and a.objective != "none":
        torch.save({**{k: v for k, v in c.items() if k != "state"}, "state": enc.model.state_dict(),
                    "merger_objective": a.objective, "merger_input": a.merger_input,
                    **({"mlp_merger": merger.state_dict()} if mlp_in else {}), "merger_base": str(a.base), "merger_steps": step}, a.save)


if __name__ == "__main__":
    main()
