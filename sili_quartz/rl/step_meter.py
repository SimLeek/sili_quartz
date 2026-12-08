"""How far one optimizer step moves each energy site's operating point: dz / std(z).

For a site fed by an adapted Linear (ContinualLoRA), z is that Linear's output (an MLP's gate_proj,
the pre-activation of the SiLU the energy site reads; an attention block's output projection, the
site itself). Per step: dz = the change in the adapter's output on a sample of this step's own input
tokens, from the weights before the optimizer step to after it; std(z) = each neuron's spread over
the step's tokens. The site's value is the median over neurons of mean_t |dz| / std(z), as in
tools/sims/setpoint_lr.py. Optimizer-agnostic: it measures the step, whatever produced it.

docs/results/2026-12-08-setpoint-lr.md: in the sim a layer stayed open while this stayed <= ~0.07
and closed at >= ~0.1, at any setpoint strength; a layer nothing else trains takes Adam's full step
from the setpoint alone, so the step size, not the setpoint's share, is what decides closing.

`trust` (None = measure only): a site whose value exceeds it has its adapter step scaled back by
trust / value (A and B both, about linear for small steps), so no step moves a site's operating
point more than `trust` of its spread. The direction (setpoint, task, wake) is untouched.

Two ways the reading can mislead (PR #8 review, both reproduced in tests/test_step_meter.py), kept
visible in `info[site]` = {tokens, distinct, flat}:
- a false 0: with fewer sampled tokens than input dims, a step orthogonal to their span leaves z
  unchanged on them. `tokens` < SAMPLE_TOKENS or few `distinct` tokens flags it (the trainer's
  windows have ~2,700 tokens, so it does not arise there).
- a false blow-up: near-constant neurons, see FLAT; `flat` is their share.
"""

from __future__ import annotations

import torch
from torch import nn

SAMPLE_TOKENS = 64  # input tokens kept per site for dz (rank-r matmuls on them after the step)
# a neuron whose spread over the sample is under FLAT x the site's largest spread is constant there:
# its ratio would measure the std clamp, not the step (PR #8 review), so it is left out of the median
# and counted. The reference is the largest spread, not the median, which is 0 once most are flat.
FLAT = 1e-3


class StepMeter:
    def __init__(self, producers: dict[int, tuple[nn.Linear, str]], lora, trust: float | None = None):
        """producers: energy site index -> (the adapted Linear whose output is z, its key in lora.A / lora.B)."""
        self.producers, self.lora, self.trust = producers, lora, trust
        self.x: dict[int, torch.Tensor] = {}
        self.std: dict[int, torch.Tensor] = {}
        self.old: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.info: dict[int, dict] = {}  # site -> tokens sampled, distinct tokens, flat neuron share
        self.active = False  # records only between begin_step and before_update (not in probes or eval)
        # registered after the adapter's hook, so the output includes the adapter
        self.handles = [lin.register_forward_hook(self._hook(i)) for i, (lin, _) in producers.items()]

    def _hook(self, i: int):
        def fn(_mod, inp, out):
            if not self.active:
                return
            with torch.no_grad():
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                z = out.detach().reshape(-1, out.shape[-1]).float()
                if len(z) < 2:
                    return
                idx = torch.linspace(0, len(x) - 1, min(SAMPLE_TOKENS, len(x)), device=x.device).long()
                self.x[i] = x[idx].float()
                self.std[i] = z.std(0)
        return fn

    def begin_step(self) -> None:
        self.x, self.std, self.info = {}, {}, {}
        self.active = True

    @torch.no_grad()
    def before_update(self) -> None:
        """Call after the backward, before any optimizer step: keep the adapters' current weights."""
        self.active = False
        self.old = {i: (self.lora.A[k].detach().clone(), self.lora.B[k].detach().clone())
                    for i, (_, k) in self.producers.items() if i in self.x}

    @torch.no_grad()
    def after_update(self) -> dict[int, float]:
        """Call after every optimizer step of the training step (before a merge). Returns site ->
        median over neurons of mean_t |dz| / std(z) (before any trust scaling), and applies the trust
        region if set."""
        out = {}
        s = self.lora.scale
        for i, (a0, b0) in self.old.items():
            k = self.producers[i][1]
            a1, b1 = self.lora.A[k], self.lora.B[k]
            x = self.x[i]
            dz = s * ((x @ a1.t()) @ b1.t() - (x @ a0.t()) @ b0.t())
            sd = self.std[i]
            live = sd >= FLAT * sd.max()
            ratio = dz.abs().mean(0)[live] / sd[live].clamp_min(1e-30)
            v = float(ratio.median()) if len(ratio) else 0.0
            self.info[i] = {"tokens": len(x), "distinct": int(torch.unique(x, dim=0).shape[0]),
                            "flat": float(1 - live.float().mean())}
            out[i] = v
            if self.trust is not None and v > self.trust:
                c = self.trust / v
                a1.copy_(a0 + c * (a1 - a0))
                b1.copy_(b0 + c * (b1 - b0))
        self.old = {}
        return out

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def energy_site_producers(model, lora, n_sites: int) -> dict[int, tuple[nn.Linear, str]]:
    """make_energy's site order (MLP act_fn per layer, then attention output per layer, then input
    sites): MLP site l -> layer l's gate_proj; attention site n_layers + l -> its o_proj / out_proj.
    Only Linears with an adapter."""
    key = {id(m): n.replace(".", "_") for n, m in lora.targets.items()}
    layers = model.model.language_model.layers
    out = {}
    for l, layer in enumerate(layers):
        att = getattr(layer, "linear_attn", None) or layer.self_attn
        for i, lin in ((l, layer.mlp.gate_proj), (len(layers) + l, getattr(att, "o_proj", None) or att.out_proj)):
            if i < n_sites and id(lin) in key:
                out[i] = (lin, key[id(lin)])
    return out
