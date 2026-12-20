"""HISTORY: lost the track A tournament (kept importable for old arms and searchable).
Predictive information of the agent's own stream (A1-A3 arms): the bias-corrected
Gaussian MI estimate, its pointwise reward, and the projections + pair bank. The MI
reward rewarded a predictable stream (pause menu, no-op strings); energy and episodic
novelty replaced it. The trainer still uses PredictiveInfo's pair bank for warm-up.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

def _logdet_cov(x: Tensor) -> Tensor:
    xc = x - x.mean(0, keepdim=True)
    cov = xc.T @ xc / (x.shape[0] - 1)
    cov = cov + 1e-5 * torch.eye(cov.shape[0], device=x.device, dtype=x.dtype)
    return torch.linalg.slogdet(cov)[1]


def wishart_bias(d: int, n: int) -> float:
    i = torch.arange(1, d + 1, dtype=torch.float64)
    return float(torch.special.digamma((n - i) / 2).sum() + d * math.log(2 / (n - 1)))


def gaussian_bc(x: Tensor, y: Tensor) -> Tensor:
    """Bias-corrected Gaussian MI in nats; differentiable in x and y."""
    n, dx, dy = x.shape[0], x.shape[1], y.shape[1]
    raw = 0.5 * (_logdet_cov(x) + _logdet_cov(y) - _logdet_cov(torch.cat([x, y], 1)))
    return raw - 0.5 * (wishart_bias(dx, n) + wishart_bias(dy, n) - wishart_bias(dx + dy, n))


@torch.no_grad()
def pointwise_mi(xb: Tensor, yb: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """log p(y|x) - log p(y) for the rows of (x, y), under the Gaussian fitted to (xb, yb)."""
    xy = torch.cat([xb, yb], 1).double()
    mu = xy.mean(0)
    cov = torch.cov(xy.T) + 1e-5 * torch.eye(xy.shape[1], dtype=torch.float64, device=xy.device)
    dx = xb.shape[1]
    sxx, sxy, syy = cov[:dx, :dx], cov[:dx, dx:], cov[dx:, dx:]
    w = torch.linalg.solve(sxx, sxy)  # (dx, dy)
    s_res = syy - sxy.T @ w
    xc, yc = x.double() - mu[:dx], y.double() - mu[dx:]
    r_cond = yc - xc @ w

    def logn(r, s):
        L = torch.linalg.cholesky(s)
        z = torch.cholesky_solve(r.T, L).T
        return -0.5 * ((r * z).sum(1) + 2 * torch.log(torch.diagonal(L)).sum())

    return (logn(r_cond, s_res) - logn(yc, syy)).float()


class PredictiveInfo(nn.Module):
    """Projections, the pair bank and the estimate for one arm. The bank keeps
    raw (d_model) features of recent pairs and is re-projected every step, so
    it never goes stale as the projections train."""

    PAST = {"A1": ("s", "a"), "A1-act": ("s",), "A1+self": ("s", "a"), "A1-lam": ("s", "a"),
            "A1+bored": ("s", "a"), "A2": ("a",), "A3": ("rA",)}

    def __init__(self, arm: str = "A1", d_model: int = 1024, d: int = 32, bank: int = 1024):
        super().__init__()
        self.arm = arm
        self.past_parts = self.PAST[arm]
        self.fut_key = "rB" if arm == "A3" else "s"
        self.proj = nn.ModuleDict({k: nn.Linear(d_model, d) for k in ("s", "a", "rA", "rB")})
        self.self_head = nn.Linear(d, d) if arm == "A1+self" else None
        self.d, self.bank_size = d, bank
        self.bank: dict[str, Tensor] | None = None  # raw past parts + "future"
        self.noise_seed = 0

    def ready(self) -> bool:
        """Enough banked pairs for a covariance in the joint dimension."""
        dx = self.d * len(self.past_parts)
        return self.bank is not None and self.bank["future"].shape[0] >= 2 * (dx + self.d)

    @property
    def bank_rows(self) -> int:
        return 0 if self.bank is None else self.bank["future"].shape[0]

    def _project(self, raw: dict[str, Tensor], ref: dict[str, Tensor] | None = None,
                 noise: bool = True) -> tuple[Tensor, Tensor]:
        """Project, standardize each dimension by the bank's statistics (ref), and add
        unit Gaussian noise: the estimate is then the MI of a noisy channel, at most
        1/2 log 2 nats per dimension, so a static (near-deterministic) code cannot
        drive it to infinity."""
        ref = raw if ref is None else ref

        def code(k_list, r_src, r_ref, stream):
            z = torch.cat([self.proj[k](r_src[k].float()) for k in k_list], 1)
            zr = torch.cat([self.proj[k](r_ref[k].float()) for k in k_list], 1)
            z = (z - zr.mean(0)) / (zr.std(0) + 1e-5)
            if noise:
                g = torch.Generator(device=z.device).manual_seed(2 * self.noise_seed + stream)
                z = z + torch.randn(z.shape, generator=g, device=z.device)
            return z

        x = code(self.past_parts, raw, ref, 0)
        fut = {self.fut_key: raw["future"]}
        fut_ref = {self.fut_key: ref["future"]}
        y = code((self.fut_key,), fut, fut_ref, 1)
        return x, y

    def forward(self, feats: dict[str, Tensor]) -> dict:
        """feats: name -> (T, d_model) for consecutive turns."""
        raw = {k: feats[k][:-1] for k in self.past_parts}
        raw["future"] = feats[self.fut_key][1:]
        out = {"pairs": raw["future"].shape[0]}
        self.noise_seed += 1
        if not self.ready():
            out["mi"] = None
            out["reward"] = torch.zeros(out["pairs"], device=raw["future"].device)
        else:
            both = {k: torch.cat([self.bank[k], raw[k]], 0) for k in raw}
            xa, ya = self._project(both)
            nb = self.bank["future"].shape[0]
            xb, yb, x, y = xa[:nb], ya[:nb], xa[nb:], ya[nb:]
            out["mi"] = gaussian_bc(xa, ya)
            out["reward"] = pointwise_mi(xb.detach(), yb.detach(), x.detach(), y.detach())
        if self.self_head is not None:
            a = self.proj["a"](feats["a"].float())
            s_ = self.proj["s"](feats["s"].float())
            out["self_loss"] = (self.self_head(s_[:-1]) - a[1:].detach()).pow(2).mean()
        self._push({k: v.detach() for k, v in raw.items()})
        return out

    def _push(self, raw: dict[str, Tensor]) -> None:
        if self.bank is None:
            self.bank = raw
        else:
            self.bank = {k: torch.cat([self.bank[k], v], 0)[-self.bank_size:] for k, v in raw.items()}


