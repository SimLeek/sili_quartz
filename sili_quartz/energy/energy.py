"""Homeostatic neuron energy: what each part is for, its default, and its trade-off.

Two implementations share these parts:
- `EnergyDynamics` (here): the torch port of sili__new `sili/energy.py`, reference and tests.
- `energy_scan.ScanEnergy`: the fast GPU version that the actor and trainer run. It uses p = 1, no
  wake gate and fire-resets-to-zero; its KLs use these shared functions on a soft count scaled to
  each site's mean activity, with the density measured per site.

Use `energy_scan.ScanEnergy` for new work (the next RL PR and after): it is the version tested in
EnergyWrapper (`energywrap/scan_energy.py`, same code, synced at sili_quartz d05a834) and the only one with
self-set setpoints. `EnergyDynamics` stays as the sili__new reference, the shared constants and KLs, and
the older per-token hooks (`energy_hooks.NeuronEnergy`).

Design rationale per parameter: sili__new `docs/research/energy.rst`. Invariants (|e| <= 2 is
positively invariant, etc.): sili__new `energy-proofs.md`. Every part answers a different general
problem, so each one is needed (user, 2026-12-08; docs/UNUSUAL.md, "Learning signals and health").

Each neuron carries an energy e. Per call: e += drive + noise - activation_cost * |h| (with decay).
Then the parts below act.

| part | the problem it solves | default | trade-off / evidence |
|---|---|---|---|
| dead zone (`activation_threshold`) | numerically silent activity should not cost energy | 1e-4 | none measured |
| forced fire (e >= 2: output 2, energy reset) | neurons that never fire never get a gradient | on | alone, without the setpoint, it destabilized training at a high lr (capacity, section 4) |
| shut-off (e <= -2: output held) | runaway always-on neurons, pathological attractors | on | at equilibrium it silences neurons > 5% above their site mean (screen-Eint_c) |
| setpoint error (`reactivity`, `setpoint`) | same, as a gradient: raise a too-quiet neuron's abs(h), lower a too-busy one's | REACTIVITY_DEFAULT = 0.03 per token (ScanEnergy and the trainer too), setpoint 1.0 | per token (mean over the call's tokens; the old r x T): good ~0.02-0.03, collapse above ~0.3 (`check_reactivity`, setpoint-vs-kl). It is what keeps training stable at a 30x lr (capacity, section 4), but only applied through Adam with the task; under Adam, closing starts once an energized layer's per-step dz / std(z) passes ~0.1 (setpoint-lr). A lower setpoint hurt less (kl-energy-arm) |
| wake gradient (`fire_wake_gradient`) | a fired neuron outputs a constant, so firing alone teaches it nothing | WAKE_GRADIENT = 1e-2 | steadies training at a high lr; +-0.002 fvu at the normal lr; 1e-3 was worse (capacity, section 4) |
| population KL (`precision`) | duplicate neurons that co-fire, so the per-token active count swings | PRECISION_DEFAULT = 0.05 (pretrained hooks and ScanEnergy too; 0 = off) | soft count, has a gradient. Blind to balanced duplicates (bend kl_duplicates). Costs capacity where nothing is duplicated (capacity, section 1) |
| per-unit KL (`unit_precision`) | duplicates of frequent features; revives dying units when the soft count sees the pre-activation | None = same as precision (both KLs; 0 = off) | blind to the other kind. +12% effective width where a plain layer loses units at a high lr, -20% where it loses none (capacity, sections 1 and 3) |
| KL density (`density`) | the target active share | per caller | a capacity knob: 0.25 beat 0.1 everywhere in the sim. Match the data's real activity. Must stay <= 0.8 p |
| top-p ceiling (`p`) | a compute / power budget, not a sparsity target | per caller (pretrained: 1) | should rarely bind; sparsity comes from the KL and the shut-off |
| wake gate (`wake_gate_steps`) | let a neuron that just fired settle before it competes again | off | not used in track A |

ScanEnergy only (EnergyWrapper's RNN tests, 2026-12-18 to 2026-12-20; EnergyWrapper docs/results):

| part | the problem it solves | default | trade-off / evidence |
|---|---|---|---|
| site mean = activation mean (`ScanSite.mean`) | a fresh (zero- or random-init) net has no healthy reference to measure the mean from | E abs(act(z)), z ~ N(0, 1) (tanh .556, leaky ReLU .403, softplus .806), EnergyWrapper `example/ensemble/train.activation_mean` | matches the reference mean. Room ~1-3x (3x best on delay); 10x a mild loss; <= 0.3x a cliff (~100% forced). Err high, not low (sensitivity sweep of the fixed mean, 2026-12-18; no results doc) |
| self-set setpoints (`ScanSite.rate_tau`, `rate_floor`, `rate_ceiling`) | per-neuron setpoints without a reference network's rates | off in ScanSite (None); EnergyWrapper's default: rate_tau 1e3 tokens, bounds [0.1, 10] x the site mean | tau 1e3 beats 1e4 (1e4 forces 16-76%); tau 100 never forces (the setpoint copies the state) (self-set setpoint sweep, 2026-12-18; no results doc) |
| setpoint source (`ScanSite.rate_source`) | "out" traps a neuron after a quiet stretch: a low setpoint shuts it off, the shut-off reads as silence, the setpoint stays at its floor | "mixed": the output, except a shut-off entry counts the neuron's own activity | default (2026-12-20-energy-default-decision.md): smallest worst-case loss; vs reference setpoints delay +1.6-2.1, latch -.03-.11; vs "out" latch / task switch better, seizure-init rescue worse. "in" (energy's input; removed 2026-12-20) freed setpoints but energy almost never acted |
| dose (`set_dose`) | one multiplier on cost and noise (drive follows cost) | 0.33 fixed | no tuner separated doses per task (2026-12-19-energy-self-tuning.md); dose controllers from the loss alone failed (2026-12-19-energy-dose-control.md) |
| actor-critic on the activation mean (EnergyWrapper `self_tune.ActorCritic`, sigma floor 0.2) | per-model activation mean from the task loss | alternative, off | best on latch-like memory and after a quiet task; costs delay and left 19-29% of neurons dead after a long curriculum. For nets annealed (sleep) regularly. Decaying authority (`rate_source="blend"`) untested with real annealing (2026-12-20-energy-final-verify.md) |

Not in sili_quartz: EnergyWrapper's wrapping helpers (`measure_sites`, `set_rates`, `wrap_scan_energy`)
and `self_tune.py`.

Setpoint vs KL (bend_proofs/setpoint_vs_kl): the setpoint pulls the units of a duplicate pair toward
equal activity, and the setpoint value cancels out of the split. In training, pairs separate by
reassignment with both units still on, so the two parts don't fight in practice.

Activations: put energy after an activation that passes gradient for negative inputs (SiLU, GELU,
tanh, leaky ReLU, softplus; SiLU in the model's `mlp.act_fn` sites). Plain ReLU, and anything else flat
at zero below zero, is NOT supported: behind it a dead unit gets no gradient from the setpoint or the
wake gradient (capacity, section 4), so forcing never teaches it to fire. The ensemble RNN
(EnergyWrapper example/ensemble, --act) confirms it: zero-init ReLU stayed fully dead with energy on.

Documents (docs/results/ unless noted):
- capacity: 2026-12-08-capacity.md;
- setpoint-lr: 2026-12-08-setpoint-lr.md (setpoint vs learning rate; cheaper closed-form modes);
- setpoint-vs-kl: 2026-12-08-setpoint-vs-kl.md;
- kl-energy-arm: 2026-12-07-kl-energy-arm.md;
- the duplicates sim: 2026-12-06-kl-duplicates-sim.md;
- screen-Eint_c: 2026-11-27-screen-Eint_c.md;
- proofs: bend_proofs/kl_duplicates, bend_proofs/setpoint_vs_kl.

Differences from sili:
- `abs_slope1_at_zero`: sili's abs backward has slope 1 at exactly 0 (so a neuron can wake from zero);
  torch's has slope 0.
- `rng` is a torch.Generator, and `noise` can be passed in (the parity tests give sili and torch the
  same draw).
- Top-p ties can resolve differently (numpy argpartition vs torch.topk).
- The KLs use a soft count and have a gradient. The helpers are shared with
  tools/sims/kl_duplicates.py. All leading dims of h count as tokens and the last dim as units.
- sili__new matches these defaults on SimLeek/sili__new#60 (open): soft KLs, unit_precision =
  precision, wake 1e-2, the per-token setpoint error and its check.

As in sili there is no batch dimension: the caller iterates batches and time.
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import Tensor, nn


def abs_slope1_at_zero(x: Tensor) -> Tensor:
    """|x| with gradient 1 at exactly 0, as in sili `cpu.py` abs_backward."""
    return torch.where(x == 0, x, x.abs())



# -- setpoint-error strength (docs/results/2026-12-08-setpoint-vs-kl.md) ---------------------------
# `reactivity` weights the setpoint error per token: reactivity / 2 * sum over units of dev^2, averaged
# over the call's tokens (until 2026-12-08 a sum over tokens, so the old reactivity x tokens is today's
# reactivity; B1c's 1e-5 over ~2,700 tokens = 0.027). Measured in the duplicates sim (64, 256 and 1024
# tokens per step): the best codes at 0.02-0.03, reconstruction worse from ~0.03, collapse (every
# activation driven to 0) between 0.2 and 1.0 at every window length; in the setpoint-lr sim 0.003-0.03
# kept a layer with no task gradient open, 0.3 cost the task. A rule from toy tasks: a different
# task-loss scale moves it, so the trainer logs the setpoint's share of each site's gradient.
REACTIVITY_DEFAULT = 0.03
REACTIVITY_WARN = 0.1
REACTIVITY_MAX = 1.0
# population and per-unit KL weight where a caller does not choose: the setting the duplicates sim
# (2026-12-06-kl-duplicates-sim.md), the capacity sim and the setpoint-lr sim were measured at; both
# KLs at it removed planted duplicates. Not measured on the pretrained model.
PRECISION_DEFAULT = 0.05
# forced firing outputs a constant, so without this it teaches the fired neuron nothing; the gradient
# is exactly WAKE_GRADIENT * a fixed random sign at each kept-fired entry (sili energy.rst,
# fire_wake_gradient). Sim (docs/results/2026-12-08-capacity.md, section 4, SiLU): 1e-2 made full energy
# the most stable arm at lr 1e-1 (fvu 0.224, sd 0.010, vs 0.513, sd 0.269 without); +-0.002 fvu at the
# normal lr; 1e-3 was worse than either.
WAKE_GRADIENT = 1e-2


def check_reactivity(reactivity: float, limit: float | None = REACTIVITY_MAX, where: str = "energy",
                     warn: bool = True) -> float:
    """Warns above REACTIVITY_WARN (when warn), raises ValueError above limit (None = no limit, for
    deliberate ablations). Returns the reactivity."""
    r = float(reactivity)
    if limit is not None and r > limit:
        raise ValueError(
            f"{where}: reactivity {r:g} > {limit:g}. The setpoint error collapsed the code above ~0.3 in "
            f"the duplicates sim at every window length (docs/results/2026-12-08-setpoint-vs-kl.md); good "
            f"codes at ~{REACTIVITY_DEFAULT}. Lower it, or pass limit None for an ablation.")
    if warn and r > REACTIVITY_WARN:
        warnings.warn(f"{where}: reactivity {r:.3g} (> {REACTIVITY_WARN}): in the duplicates sim the code "
                      f"degraded from ~0.03 and collapsed between 0.2 and 1.0 "
                      f"(docs/results/2026-12-08-setpoint-vs-kl.md)", stacklevel=3)
    return r

# -- sparsity priors (shared with tools/sims/kl_duplicates.py, whose results they reproduce) -------


def kl_bernoulli(r: Tensor, d: float) -> Tensor:
    """KL(Bernoulli(r) || Bernoulli(d)) elementwise, r clamped to (1e-5, 1 - 1e-5)."""
    r = r.clamp(1e-5, 1 - 1e-5)
    return r * torch.log(r / d) + (1 - r) * torch.log((1 - r) / (1 - d))


def soft_active(x: Tensor, threshold: float = 0.1, width: float = 0.05) -> Tensor:
    """Differentiable 'is active': sigmoid((x - threshold) / width). The sim passes the
    pre-activation (negative when off); energy passes |h|, where a silent unit sits at 0, so it uses
    width = threshold / 5 (a silent unit counts 0.007)."""
    return torch.sigmoid((x - threshold) / width)


def _masked_mean(act: Tensor, mask: Tensor | None, dim: int) -> tuple[Tensor, Tensor]:
    if mask is None:
        return act.mean(dim), torch.ones(act.shape[1 - dim], dtype=torch.bool, device=act.device)
    m = mask.to(act.dtype)
    cnt = m.sum(dim)
    return (act * m).sum(dim) / cnt.clamp_min(1), cnt > 0


def population_kl(act: Tensor, density: float, mask: Tensor | None = None) -> Tensor:
    """act: (rows = tokens, units). Per token, the share of active units vs density; mean over
    tokens. mask (same shape, bool): units that count (energy's stale units); rows with none skip."""
    share, ok = _masked_mean(act, mask, 1)
    return kl_bernoulli(share[ok], density).mean() if bool(ok.any()) else act.sum() * 0


def unit_rates(act: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Per unit, its firing rate over the rows (tokens) of this call; (rates, units with any row)."""
    return _masked_mean(act, mask, 0)


def unit_kl(act: Tensor, density: float, mask: Tensor | None = None) -> Tensor:
    """Per unit, its firing rate over the tokens vs density; mean over units."""
    rate, ok = unit_rates(act, mask)
    return kl_bernoulli(rate[ok], density).mean() if bool(ok.any()) else act.sum() * 0


def _apply_energy_dynamics(
    h: Tensor,
    energy: Tensor,
    drive: float,
    activation_cost: float,
    precision: float,
    density: float,
    exploration: float = 0.001,
    setpoint: float = 1.0,
    activation_threshold: float = 1e-4,
    reactivity: float = REACTIVITY_DEFAULT,
    p: float = 0.05,
    fire_reset_to_zero: bool = False,
    fire_cost: float | None = None,
    fire_wake_gradient: float | None = None,
    wake_sign: Tensor | None = None,
    rng: torch.Generator | None = None,
    wake_gate_steps: int | None = None,
    steps_since_fired: Tensor | None = None,
    decay: float = 0.0,
    noise: Tensor | None = None,
    unit_precision: float = 0.0,
    unit_rate: Tensor | None = None,
    rate_decay: float = 0.01,
    kl_threshold: float = 0.1,
    kl_width: float = 0.02,
) -> tuple[Tensor, Tensor, Tensor, float, Tensor, Tensor]:
    """Returns h_out, new_energy, aux_loss, actual_p, kept_indices, new_steps_since_fired."""
    n = h.numel()
    device = h.device
    h_np = h.detach().float().reshape(-1)  # decisions are made outside the graph
    energy_flat = energy.detach().to(device, torch.float32).reshape(-1).clone()

    # 1. dead zone
    alive = h_np.abs() > activation_threshold
    h_dz = h_np * alive

    # 2. energy update
    if noise is None:
        noise_device = rng.device if rng is not None else device
        noise = exploration * torch.randn(n, generator=rng, device=noise_device)
    noise = noise.to(device, torch.float32).reshape(-1)

    if steps_since_fired is None:
        ssf_flat = torch.zeros(n, dtype=torch.long, device=device)
    else:
        ssf_flat = steps_since_fired.to(device).reshape(-1)
    if wake_gate_steps is None:
        stale = torch.ones(n, dtype=torch.bool, device=device)
    else:
        stale = ssf_flat >= wake_gate_steps
    new_energy = energy_flat * (1.0 - decay) + drive + noise - activation_cost * h_dz.abs()

    # 3. hard thresholds (integrate and fire)
    fire_mask = (new_energy >= 2.0) & stale
    shutoff_mask = (new_energy <= -2.0) & stale
    shutoff_values = torch.where(shutoff_mask, energy_flat + 2.0, 0.0)
    new_energy = torch.where(shutoff_mask, -2.0, new_energy)
    if fire_reset_to_zero:
        fired_energy = torch.zeros_like(new_energy)
    elif fire_cost is not None:
        fired_energy = new_energy - float(fire_cost)
    else:
        fired_energy = new_energy - 2.0 * activation_cost
    new_energy = torch.where(fire_mask, fired_energy, new_energy)
    new_energy = torch.where(stale, new_energy, energy_flat)  # awake neurons are frozen

    # 4. hard-ceiling top-p gate: fired by energy first, then the others by |h|
    all_stale = wake_gate_steps is None
    n_stale = n if all_stale else int(stale.sum())
    k = max(1, round(p * n_stale)) if n_stale > 0 else 0
    if all_stale and k >= n:  # nothing competes: no sort, and no waiting on the GPU
        kept_fire_mask = fire_mask
        kept_nfire_mask = ~fire_mask
    else:
        fire_idx = fire_mask.nonzero().squeeze(1)
        non_fire_idx = (stale & ~fire_mask).nonzero().squeeze(1)
        n_fired = len(fire_idx)

        kept_nfire = non_fire_idx[:0]
        if n_fired >= k:
            kept_fire = fire_idx[new_energy[fire_idx].topk(k, sorted=False).indices]
        else:
            kept_fire = fire_idx
            fill_k = min(k - n_fired, len(non_fire_idx))
            if fill_k > 0:
                scores = h_dz[non_fire_idx].abs()
                kept_nfire = non_fire_idx[scores.topk(fill_k, sorted=False).indices]

        kept_fire_mask = torch.zeros(n, dtype=torch.bool, device=device)
        kept_fire_mask[kept_fire] = True
        kept_nfire_mask = torch.zeros(n, dtype=torch.bool, device=device)
        kept_nfire_mask[kept_nfire] = True
    shutoff_in_kept = kept_nfire_mask & shutoff_mask
    normal_kept = kept_nfire_mask & ~shutoff_mask & alive

    # 5. h_out: kept -> h, fired/shutoff -> constant, suppressed -> 0, awake -> h
    gate = (normal_kept | ~stale).to(h.dtype)
    const = torch.where(kept_fire_mask, 2.0, torch.where(shutoff_in_kept, shutoff_values, 0.0))
    h_out = h * gate.reshape(h.shape) + const.to(h.dtype).reshape(h.shape)

    # 6. aux_loss
    n_active = int(
        normal_kept.sum()
        + kept_fire_mask.sum()
        + (shutoff_in_kept & (const.abs() > activation_threshold)).sum()
    )
    actual_p = n_active / n_stale if n_stale > 0 else 0.0
    # Two KLs, both needed (bend_proofs/kl_duplicates): population (per token, the share of active
    # units vs density) and per-unit (each unit's rate over the call's tokens vs density). Each
    # catches duplicate neurons the other can't: co-firing copies swing the per-token count
    # (population); copies of a frequent feature both sit above density (per-unit). Both on a soft
    # count, so they have a gradient (as in tools/sims/kl_duplicates.py, which shows duplicates
    # die out under them): the gate stays hard (which units are kept is energy's decision), the
    # count of a kept unit is soft_active(|h|), fired and held shut-off units count 1 with no
    # gradient (their output is a constant). Rows = tokens (all leading dims), units = last dim;
    # only stale units count. unit_rate (EMA over calls of each unit's rate) is state for logging.
    kl_val = h.new_zeros((), dtype=torch.float32)
    if precision > 0.0 or (unit_precision > 0.0 and unit_rate is not None):
        d_units = h.shape[-1] if h.dim() > 0 else 1
        const_on = (kept_fire_mask | (shutoff_in_kept & (const.abs() > activation_threshold))).float()
        soft = soft_active(abs_slope1_at_zero(h.reshape(-1).float()), kl_threshold, kl_width)
        act = (soft * normal_kept.float() + const_on).reshape(-1, d_units)
        mask = None if all_stale else stale.reshape(-1, d_units)
        if precision > 0.0:
            kl_val = kl_val + precision * population_kl(act, density, mask)
        if unit_precision > 0.0 and unit_rate is not None:
            kl_val = kl_val + unit_precision * unit_kl(act, density, mask)
            with torch.no_grad():
                rate, ok = unit_rates(act, mask)
                r = unit_rate.reshape(-1)
                r[ok] = r[ok] * (1.0 - rate_decay) + rate_decay * rate[ok].to(r.device)

    # indexing, not masking: an overflowed awake |h| would give inf * 0 = nan
    h_flat = h.reshape(-1).float()
    c_stale, h_stale = energy_flat + drive + noise, h_flat
    if not all_stale:
        stale_idx = stale.nonzero().squeeze(1)
        c_stale, h_stale = c_stale[stale_idx], h_flat[stale_idx]
    new_energy_t_stale = c_stale - activation_cost * abs_slope1_at_zero(h_stale)
    # reactivity is per token (user, PR #8): summed over units, averaged over the call's tokens (all
    # leading dims of h), so one setting means the same pull at any window length
    tokens = max(h.numel() // (h.shape[-1] if h.dim() > 0 else 1), 1)
    energy_loss = (reactivity / 2.0) * ((new_energy_t_stale - setpoint) ** 2).sum() / tokens
    aux_loss = kl_val + energy_loss

    if fire_wake_gradient is not None:
        kept_fire = kept_fire_mask.nonzero().squeeze(1)
        if len(kept_fire) > 0:
            assert wake_sign is not None, "wake_sign is required when fire_wake_gradient is set"
            signs = wake_sign.to(device, torch.float32).reshape(-1)[kept_fire]
            aux_loss = aux_loss + (h_flat[kept_fire] * (fire_wake_gradient * signs)).sum()

    kept_indices = (normal_kept | kept_fire_mask | shutoff_in_kept).nonzero().squeeze(1)
    new_ssf = torch.where(kept_fire_mask, 0, ssf_flat + 1)
    return (
        h_out,
        new_energy.reshape(h.shape),
        aux_loss,
        actual_p,
        kept_indices,
        new_ssf.reshape(h.shape),
    )


class EnergyDynamics(nn.Module):
    """Per-region homeostatic energy (the parts, defaults and trade-offs: this module's docstring).
    Nothing here is trained by the optimizer; aux_loss carries the setpoint error, the KLs and the
    wake gradient into the caller's backward.

    >>> ed = EnergyDynamics(drive=0.15, activation_cost=0.08, precision=0.04, density=0.25, p=0.5)
    >>> h_out, aux_loss, actual_p = ed(h)
    >>> (task_loss(h_out) + aux_loss).backward()
    """

    def __init__(
        self,
        drive: float,
        activation_cost: float,
        precision: float,
        density: float,
        exploration: float = 0.001,
        setpoint: float = 1.0,
        activation_threshold: float = 1e-4,
        reactivity: float = REACTIVITY_DEFAULT,
        p: float = 0.05,
        fire_reset_to_zero: bool = False,
        fire_cost: float | None = None,
        fire_wake_gradient: float | None = WAKE_GRADIENT,
        wake_seed: int = 0,
        rng: torch.Generator | None = None,
        wake_gate_steps: int | None = None,
        stagger_wake_init: bool = False,
        decay: float = 0.0,
        unit_precision: float | None = None,
        rate_decay: float = 0.01,
        kl_threshold: float = 0.1,
        kl_width: float = 0.02,
        reactivity_limit: float | None = REACTIVITY_MAX,
    ):
        super().__init__()
        assert np.finfo(np.float32).eps * 2 <= activation_cost <= 4.0, (
            "activation_cost (gamma) must be positive and <= 4.0"
        )
        assert 0.0 < density < 1.0, "density (beta) must be in (0, 1)"
        assert 0.0 < p <= 1.0, "p must be in (0, 1]"
        assert decay >= 0.0, "decay must be non-negative"
        if decay > 0.0:
            assert drive > 2.0 * decay, "drive must exceed 2*decay or a quiet neuron can never fire"
        assert density <= p * 0.8, "density must stay below 0.8*p: p is a ceiling, not the sparsity target"

        self._energy_start = max(0.0, 2.0 - drive * 10)
        self.drive = float(drive)
        self.activation_cost = float(activation_cost)
        self.precision = float(precision)
        self.density = float(density)
        self.exploration = float(exploration)
        self.setpoint = float(setpoint)
        self.activation_threshold = float(activation_threshold)
        self.reactivity = float(reactivity)
        self.p = float(p)
        self.fire_reset_to_zero = bool(fire_reset_to_zero)
        self.fire_cost = None if fire_cost is None else float(fire_cost)
        self.fire_wake_gradient = None if fire_wake_gradient is None else float(fire_wake_gradient)
        self.wake_seed = int(wake_seed)
        self.rng = rng
        self.wake_gate_steps = None if wake_gate_steps is None else int(wake_gate_steps)
        self.stagger_wake_init = bool(stagger_wake_init)
        self.decay = float(decay)
        # per-unit rate KL (0 = off; see _apply_energy_dynamics and bend_proofs/kl_duplicates)
        # None = the same as precision (both KLs, the measured setting; as in sili__new); 0 = off
        self.unit_precision = float(precision) if unit_precision is None else float(unit_precision)
        assert self.unit_precision >= 0.0 and 0.0 < rate_decay <= 1.0
        self.rate_decay = float(rate_decay)
        assert kl_width > 0.0
        self.kl_threshold, self.kl_width = float(kl_threshold), float(kl_width)
        # reactivity above this raises, above REACTIVITY_WARN warns (once)
        self.reactivity_limit = reactivity_limit
        self._reactivity_warned = False

        # running state, shaped by the first h it sees
        self.energy: Tensor | None = None
        self.steps_since_fired: Tensor | None = None
        self._wake_sign: Tensor | None = None
        self.unit_rate: Tensor | None = None  # each unit's (last dim) running rate (per-unit KL only)

        self.aux_loss: Tensor | None = None
        self.actual_p: float = 0.0
        self.kept_indices: Tensor | None = None

    def get_extra_state(self) -> dict:
        return {"energy": self.energy, "steps_since_fired": self.steps_since_fired, "unit_rate": self.unit_rate}

    def set_extra_state(self, state: dict) -> None:
        self.energy = state["energy"]
        self.steps_since_fired = state["steps_since_fired"]
        self.unit_rate = state.get("unit_rate")

    def forward(
        self, h: Tensor, density_override: float | None = None, noise: Tensor | None = None
    ) -> tuple[Tensor, Tensor, float]:
        if self.energy is None or self.energy.shape != h.shape:
            self.energy = torch.full(h.shape, self._energy_start, dtype=torch.float32, device=h.device)
            self._wake_sign = None
            if self.wake_gate_steps is not None and self.stagger_wake_init:
                if self.rng is not None:
                    ssf = torch.randint(
                        self.wake_gate_steps, h.shape, generator=self.rng, device=self.rng.device
                    )
                else:
                    draw = np.random.RandomState(self.wake_seed).randint(0, self.wake_gate_steps, h.shape)
                    ssf = torch.as_tensor(draw, dtype=torch.long)
                self.steps_since_fired = ssf.to(h.device)
            else:
                self.steps_since_fired = torch.zeros(h.shape, dtype=torch.long, device=h.device)

        if self.fire_wake_gradient is not None and self._wake_sign is None:
            signs = np.random.RandomState(self.wake_seed).choice([-1.0, 1.0], size=h.numel())
            self._wake_sign = torch.as_tensor(signs, dtype=torch.float32, device=h.device)

        density = self.density if density_override is None else float(density_override)
        if self.reactivity > 0.0 and torch.is_grad_enabled() and h.requires_grad:
            check_reactivity(self.reactivity, self.reactivity_limit, "EnergyDynamics", warn=not self._reactivity_warned)
            self._reactivity_warned = self._reactivity_warned or self.reactivity > REACTIVITY_WARN
        units = h.shape[-1] if h.dim() > 0 else 1
        if self.unit_precision > 0.0 and (self.unit_rate is None or self.unit_rate.shape != (units,)):
            self.unit_rate = torch.full((units,), density, dtype=torch.float32, device=h.device)  # start at target
        elif self.unit_rate is not None and self.unit_rate.is_inference() and not torch.is_inference_mode_enabled():
            self.unit_rate = self.unit_rate.clone()  # made under inference_mode (the actor), updated in place here
        (h_out, self.energy, aux_loss, self.actual_p, self.kept_indices, self.steps_since_fired) = (
            _apply_energy_dynamics(
                h,
                self.energy,
                self.drive,
                self.activation_cost,
                self.precision,
                density,
                self.exploration,
                self.setpoint,
                self.activation_threshold,
                self.reactivity,
                self.p,
                self.fire_reset_to_zero,
                self.fire_cost,
                self.fire_wake_gradient,
                self._wake_sign,
                self.rng,
                self.wake_gate_steps,
                self.steps_since_fired,
                self.decay,
                noise,
                self.unit_precision,
                self.unit_rate,
                self.rate_decay,
                self.kl_threshold,
                self.kl_width,
            )
        )
        self.aux_loss = aux_loss.detach()  # for logging; holding the graph would leak it across steps
        return h_out, aux_loss, self.actual_p
