"""C-TeC's temporal-contrastive exploration reward (Ahmed et al., ICLR 2026, "Temporal Representations for
Exploration"), as pieces any model can use: phi(s, a) and psi(s_f) are unit vectors from the caller's encoders
(a separate critic, or heads on the actor's own columns), similarity -||phi - psi|| / temperature.

- sample_futures: each anchor's positive s_{t+d}, P(d) proportional to gamma^d from d = 0 up to the end of its
  life in the window (a death never lets a positive cross into the next life);
- infonce: each anchor's own positive against every other anchor's, cross-entropy over the batch;
- mc_reward: the paper's Monte Carlo reward, r_t = sum over later steps t + d of the same life and window of
  gamma^(d-1) ||phi_t - psi_{t+d}||, read with no gradient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def sample_futures(dones: Tensor, gamma: float, gen: torch.Generator) -> Tensor:
    """dones (T, B) (step t's action ended the life) -> (T, B) index j >= t of each anchor's positive."""
    T, B = dones.shape
    d = dones.bool().cpu()
    idx = torch.zeros(T, B, dtype=torch.long)
    for b in range(B):
        end = T - 1
        for t in reversed(range(T)):
            if d[t, b]:
                end = t
            w = gamma ** torch.arange(end - t + 1, dtype=torch.float64)
            idx[t, b] = t + int(torch.multinomial(w / w.sum(), 1, generator=gen))
    return idx.to(dones.device)


def infonce(p: Tensor, q: Tensor, log_temp: Tensor) -> tuple[Tensor, float]:
    """p, q (N, d) unit vectors, row i of q the positive of row i of p. Returns the loss and its accuracy."""
    logits = -torch.cdist(p, q) / log_temp.exp()
    lab = torch.arange(len(p), device=p.device)
    return F.cross_entropy(logits, lab), float((logits.argmax(-1) == lab).float().mean())


@torch.no_grad()
def mc_reward(p: Tensor, q: Tensor, dones: Tensor, gamma: float) -> Tensor:
    """p, q (T, B, d), dones (T, B) -> r (T, B)."""
    T, B, _ = p.shape
    dev = p.device
    tt = torch.arange(T, device=dev)
    off = tt[None, :] - tt[:, None]  # (anchor t, future j): j - t
    life = torch.cumsum(torch.cat([torch.zeros(1, B, device=dev), dones[:-1].float()]), 0)
    r = torch.zeros(T, B, device=dev)
    for b in range(B):
        same = (life[:, b][None, :] == life[:, b][:, None]) & (off >= 1)
        w = torch.where(same, gamma ** (off - 1).clamp(min=0).float(), torch.zeros((), device=dev))
        r[:, b] = (torch.cdist(p[:, b].float(), q[:, b].float()) * w).sum(1)
    return r
