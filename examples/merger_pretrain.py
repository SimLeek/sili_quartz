"""Train only the merger (the down-projection to merged tokens) of a column-encoder checkpoint, blocks frozen.

    python examples/merger_pretrain.py --base RUN.pt --objective jepa|vicreg|jepa_vicreg|vae --out M.jsonl
        --save M.pt --data ~/datasets/ucf101/prep_64_10fps [--steps 10000] [--batch 16] [--lr 3e-4]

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
Energy is off (the blocks are frozen; the merger trains on its objective alone). The saved checkpoint has the
base's format with the new merger, for tools/probes/encoder_probe.py.

Logged every --log-every steps: the objective's parts, and on held-out clips the merged tokens' mean per-
dimension spread and their participation ratio (effective number of dimensions used, 1 = collapsed).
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

from sili_quartz.vision.column_encoder import ColumnEncoder, EncoderSpec  # noqa: E402
from sili_quartz.vision.video_data import VideoSplit  # noqa: E402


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
    ap.add_argument("--objective", choices=("jepa", "vicreg", "jepa_vicreg", "vae"), required=True)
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
    merger = enc.model.merger
    for p in merger.parameters():
        p.requires_grad_(True)
    out = spec.out
    extra = nn.ModuleDict()
    if a.objective in ("jepa", "jepa_vicreg"):
        extra["pred"] = nn.Sequential(nn.Linear(out, 2 * out), nn.GELU(), nn.Linear(2 * out, out))
    if a.objective == "vae":
        extra["logvar"] = nn.Linear(out, out)
        extra["dec"] = nn.Linear(out, spec.width * spec.merge ** 2)
    extra = extra.to(a.device)
    target = copy.deepcopy(merger).requires_grad_(False) if a.objective == "jepa" else None
    params = list(merger.parameters()) + list(extra.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    x_in: list[torch.Tensor] = []  # the merger's input, per forward
    merger.register_forward_pre_hook(lambda _m, args: x_in.append(args[0]))

    train = VideoSplit(a.data / f"train{a.split}.u8", a.data / f"train{a.split}.json")
    test = VideoSplit(a.data / f"test{a.split}.u8", a.data / f"test{a.split}.json")
    rng, eval_rng = np.random.default_rng(a.seed), np.random.default_rng(12345)

    def draw(split, r, n):
        x = split.sample(n, a.length, r, a.device)
        return (x + 1) / 2 if unit else x

    eval_clips = [draw(test, eval_rng, 16) for _ in range(4)]
    m_tok = (spec.grid // spec.merge) ** 2
    windows = a.length - spec.temporal + 1

    def merged_of(clips):
        """(B, windows, tokens, out) merged tokens and the merger's input (B, windows, tokens, 4 x width)."""
        x_in.clear()
        z, _ = enc(clips)
        b = clips.shape[0]
        x = x_in[-1].reshape(b, windows, m_tok, -1)
        return z.reshape(b, windows, m_tok, out), x

    log = open(a.out, "w")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}}) + "\n")
    t0 = time.time()
    for step in range(1, a.steps + 1):
        merger.train()
        z, x = merged_of(draw(train, rng, a.batch))
        parts = {}
        if a.objective == "jepa":
            with torch.no_grad():
                tz = target(x[:, 1:].reshape(-1, x.shape[-1]).reshape(-1, spec.width)).reshape(-1, out)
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
            xt = F.layer_norm(x.reshape(-1, spec.width), (spec.width,)).reshape(-1, x.shape[-1])
            parts["recon"] = F.mse_loss(extra["dec"](zs), xt)
            parts["kl"] = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean()
            loss = parts["recon"] + a.beta * parts["kl"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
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
    if a.save:
        torch.save({**{k: v for k, v in c.items() if k != "state"}, "state": enc.model.state_dict(),
                    "merger_objective": a.objective, "merger_base": str(a.base), "merger_steps": step}, a.save)


if __name__ == "__main__":
    main()
