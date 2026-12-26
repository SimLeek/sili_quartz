"""Interval bound propagation (IBP): bounds of a network's outputs over a box of its inputs, and from the
logits' bounds each action's largest possible probability (tools/craftax_do_check.py: can a run ever take DO
facing a tree). Every linear layer maps a box to a box exactly per unit (centre W c + b, radius |W| r); a
monotone or one-dip activation maps intervals exactly. The logits' intervals give, for each action a,

    p(a) <= exp(u_a) / (exp(u_a) + sum_{b != a} exp(l_b))

over every input in the box: a proof, but loose (unit correlations are dropped), so informative only when
it is small.
"""

from __future__ import annotations

import torch
import torch.nn as nn

_SILU_ARGMIN = -1.2784645  # silu's minimum: x = -1 - W(1/e)
_SILU_MIN = -0.2784645


def ibp(module: nn.Module, lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Elementwise bounds of module(x) for every x with lo <= x <= hi (an nn.Sequential of Linear and
    ReLU / SiLU / Tanh / Identity, activations possibly wrapped with an `inner`)."""
    if isinstance(module, nn.Sequential):
        for m in module:
            lo, hi = ibp(m, lo, hi)
        return lo, hi
    if hasattr(module, "inner") and not isinstance(module, nn.Linear):
        return ibp(module.inner, lo, hi)
    if isinstance(module, nn.Linear):
        c, r = (hi + lo) / 2, (hi - lo) / 2
        c2 = c @ module.weight.T + (module.bias if module.bias is not None else 0)
        r2 = r @ module.weight.abs().T
        return c2 - r2, c2 + r2
    if isinstance(module, (nn.ReLU, nn.Tanh, nn.Identity)):
        return module(lo), module(hi)
    if isinstance(module, nn.SiLU):
        f = nn.functional.silu
        top = torch.maximum(f(lo), f(hi))
        dip = (lo <= _SILU_ARGMIN) & (hi >= _SILU_ARGMIN)
        bot = torch.where(dip, torch.full_like(lo, _SILU_MIN), torch.minimum(f(lo), f(hi)))
        return bot, top
    raise TypeError(f"ibp: no rule for {type(module).__name__}")


def max_prob(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Upper bound of each action's softmax probability given its logits' intervals (A,)."""
    out = torch.empty_like(hi)
    for k in range(hi.shape[-1]):
        others = torch.cat([lo[..., :k], lo[..., k + 1:]], -1)
        out[..., k] = torch.sigmoid(hi[..., k] - torch.logsumexp(others, -1))
    return out
