"""Energy for a live actor and its trainer: one GPU scan over tokens, dose in a tensor.

`energy_hooks.NeuronEnergy` steps every neuron token by token from Python and
reads results back to the host, which is too slow for a 250-token frame in a
0.3 s decision and cannot run inside a CUDA graph. This is the same dynamics
for the configuration used on pretrained models (p = 1, no wake gate, fire
resets to zero) as a Triton kernel: one thread per neuron, a loop over the
call's tokens, state kept on the GPU between calls.

- The dose (drive, cost, decay, exploration) is read from a tensor, so a
  controller (the dual lambda) changes it in place, also under a CUDA graph.
- Noise comes from torch's default CUDA generator (graph-safe).
- The kernel returns a gate (0/1) and a constant per entry; the module output
  is h * gate + const, so gradients pass through kept neurons as in
  `energy.py` (fired and shut-off neurons output constants).
- Gradients without a graph: the setpoint error and the wake gradient are computed in closed form
  and added in the backward (`_AddGrad`). aux_loss() is the setpoint error's value, setpoint_shares()
  its share of each site's gradient, for logging.
- Both KLs (bend_proofs/kl_duplicates), from the shared functions in energy.py, on a soft count
  scaled to each site's mean activity; density measured per site on its first call. kl_loss() is
  their value. The parts and their trade-offs: energy.py's module docstring.

Activations: the site must follow an activation with a gradient below zero (SiLU, GELU, tanh, leaky
ReLU, softplus). Plain ReLU is not supported (energy.py's module docstring): energy's gradients reach
the weights through the activation, and a dead ReLU passes none.

`energy_scan_reference` is the plain-torch loop the kernel is tested against.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from sili_quartz.energy.energy import (PRECISION_DEFAULT, REACTIVITY_DEFAULT, REACTIVITY_MAX, REACTIVITY_WARN,
                                      WAKE_GRADIENT, check_reactivity, kl_bernoulli, population_kl, soft_active,
                                      unit_kl)

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test machines
    triton = None


ACTIVATION_THRESHOLD = 1e-4
# KL soft count: a kept entry is active when |x| is above KL_THRESHOLD x its site's mean activity (each
# site's own scale, so one setting fits every site), width KL_THRESHOLD / 5 as energy.py's soft_active
KL_THRESHOLD, KL_WIDTH = 0.1, 0.02
DENSITY_RANGE = (0.02, 0.8)  # a measured KL density is clamped here (<= 0.8 p, p = 1)


def energy_scan_reference(h: Tensor, e: Tensor, noise: Tensor, dose: Tensor, scale: float = 1.0,
                          want_c: bool = False, entry_mean: Tensor | None = None, predictive: bool = False):
    """h, noise: (T, M); e: (M,) state, updated in place; dose: [drive, cost, decay, exploration], (4,)
    or (4, M) (a dose per column, e.g. per model: ScanSite.dose_mult).
    entry_mean (T, M): a multiplier on drive and decay per entry (the activity energy balances at, entry
    by entry, e.g. the input: ScanSite.entry_mean). predictive: each entry's activity is paid for at the
    next token, against that token's drive (fire, then the input arrives: ScanSite.predictive); the first
    token pays nothing, the last token's activity is never paid for.
    Returns gate (T, M) in h's dtype and const (T, M) in h's dtype; with want_c also
    c (T, M) float32 = e * (1 - decay) + drive + noise, the energy before the activity cost."""
    if dose.dim() == 2:
        drive, cost, decay, expl = (v.float() for v in dose)
    else:
        drive, cost, decay, expl = (float(v) for v in dose)
    gates, consts, cs = [], [], []
    paid = torch.zeros_like(e)  # predictive: the last token's activity
    for t in range(h.shape[0]):
        x = h[t].float() / scale
        alive = x.abs() > ACTIVATION_THRESHOLD
        m = 1.0 if entry_mean is None else entry_mean[t].float()
        c = e * (1 - decay * m) + drive * m + expl * noise[t]
        cs.append(c.clone())
        xa = torch.where(alive, x, 0.0).abs()
        if predictive:
            xa, paid = paid, xa
        ne = c - cost * xa
        fire, shut = ne >= 2.0, ne <= -2.0
        shut_v = torch.where(shut, e + 2.0, 0.0)
        ne = torch.where(fire, 0.0, torch.where(shut, -2.0, ne))
        gates.append((~fire & ~shut & alive).to(h.dtype))
        consts.append((torch.where(fire, 2.0, shut_v) * scale).to(h.dtype))
        e.copy_(ne)
    if want_c:
        return torch.stack(gates), torch.stack(consts), torch.stack(cs)
    return torch.stack(gates), torch.stack(consts)


if triton is not None:
    @triton.jit
    def _energy_scan_kernel(h_ptr, noise_ptr, e_ptr, gate_ptr, const_ptr, dose_ptr, c_ptr, em_ptr, T, M, scale, DR,
                            DS, BLOCK: tl.constexpr, STORE_C: tl.constexpr, HAS_EM: tl.constexpr,
                            PREDICTIVE: tl.constexpr):
        # dose[k] at dose_ptr + k * DR + column * DS: (4,) is DR 1, DS 0; (4, M) is DR M, DS 1
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M
        dcol = tl.where(mask, offs, 0) * DS
        drive = tl.load(dose_ptr + 0 * DR + dcol)
        cost = tl.load(dose_ptr + 1 * DR + dcol)
        decay = tl.load(dose_ptr + 2 * DR + dcol)
        expl = tl.load(dose_ptr + 3 * DR + dcol)
        e = tl.load(e_ptr + offs, mask=mask, other=0.0)
        paid = tl.zeros((BLOCK,), dtype=tl.float32)  # PREDICTIVE: the last token's activity
        for t in range(T):
            x = tl.load(h_ptr + t * M + offs, mask=mask, other=0.0).to(tl.float32) / scale
            nz = tl.load(noise_ptr + t * M + offs, mask=mask, other=0.0)
            alive = tl.abs(x) > 1e-4
            if HAS_EM:
                m = tl.load(em_ptr + t * M + offs, mask=mask, other=1.0).to(tl.float32)
                c = e * (1.0 - decay * m) + drive * m + expl * nz
            else:
                c = e * (1.0 - decay) + drive + expl * nz
            if STORE_C:
                tl.store(c_ptr + t * M + offs, c, mask=mask)
            xa = tl.abs(tl.where(alive, x, 0.0))
            if PREDICTIVE:
                ne = c - cost * paid
                paid = xa
            else:
                ne = c - cost * xa
            fire = ne >= 2.0
            shut = ne <= -2.0
            shut_v = tl.where(shut, e + 2.0, 0.0)
            ne = tl.where(fire, 0.0, tl.where(shut, -2.0, ne))
            keep = (fire == 0) & (shut == 0) & alive
            tl.store(gate_ptr + t * M + offs, keep.to(tl.float32).to(gate_ptr.dtype.element_ty), mask=mask)
            tl.store(const_ptr + t * M + offs,
                     (tl.where(fire, 2.0, shut_v) * scale).to(const_ptr.dtype.element_ty), mask=mask)
            e = ne
        tl.store(e_ptr + offs, e, mask=mask)


_TRITON_OK: dict[int, bool] = {}


def _triton_runs(device: torch.device) -> bool:
    """Whether the kernel launches on this GPU (a Triton build may ship no image for an old arch, e.g.
    sm_61 on some machines); tried once per device, the reference loop is used where it does not."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _TRITON_OK:
        try:
            with torch.cuda.device(idx):  # Triton launches on the current device
                z = torch.zeros(1, 1, device=device)
                _energy_scan_kernel[(1,)](z, z, torch.zeros(1, device=device), torch.empty_like(z), torch.empty_like(z),
                                          torch.zeros(4, device=device), z, z, 1, 1, 1.0, 1, 0, BLOCK=256,
                                          STORE_C=False, HAS_EM=False, PREDICTIVE=False)
                torch.cuda.synchronize(device)
            _TRITON_OK[idx] = True
        except (RuntimeError, ValueError) as err:
            import warnings
            warnings.warn(f"energy_scan: Triton kernel does not run on {device} ({err}); using the torch loop")
            _TRITON_OK[idx] = False
    return _TRITON_OK[idx]


def energy_scan(h: Tensor, e: Tensor, noise: Tensor, dose: Tensor, scale: float = 1.0, want_c: bool = False,
                entry_mean: Tensor | None = None, predictive: bool = False):
    """Same contract as energy_scan_reference; Triton on CUDA where it runs, the loop elsewhere."""
    if triton is None or not h.is_cuda or not _triton_runs(h.device):
        return energy_scan_reference(h, e, noise, dose, scale, want_c, entry_mean, predictive)
    h = h.contiguous()
    T, M = h.shape
    dose = dose.contiguous()
    assert dose.shape in ((4,), (4, M)), f"dose {tuple(dose.shape)}: expected (4,) or (4, {M})"
    dr, ds = (M, 1) if dose.dim() == 2 else (1, 0)
    gate = torch.empty_like(h)
    const = torch.empty_like(h)
    c = torch.empty((T, M), device=h.device, dtype=torch.float32) if want_c else gate
    if entry_mean is not None:
        assert entry_mean.shape == (T, M), (tuple(entry_mean.shape), (T, M))
        entry_mean = entry_mean.float().contiguous()
    block = 256
    with torch.cuda.device(h.device):  # Triton launches on the current device
        _energy_scan_kernel[(triton.cdiv(M, block),)](h, noise, e, gate, const, dose, c,
                                                     gate if entry_mean is None else entry_mean, T, M,
                                                     float(scale), dr, ds, BLOCK=block, STORE_C=want_c,
                                                     HAS_EM=entry_mean is not None, PREDICTIVE=predictive)
    return (gate, const, c) if want_c else (gate, const)


class _AddGrad(torch.autograd.Function):
    """Identity forward; backward adds energy's precomputed gradients to whatever flows back: the
    setpoint error's (its share |sp| / (|sp| + |g|) of the site's gradient recorded in
    owner.share_stats), the wake gradient and the KLs'. Skipped while owner.inject is False (a second backward over the same graph, e.g. the tether's, must not add them again).
    Inside a checkpointed layer it is recomputed with the forward, so nothing is kept across the step."""

    @staticmethod
    def forward(ctx, x, sp, wake, kl, owner, i):
        ctx.save_for_backward(sp, wake, kl)
        ctx.owner, ctx.i = owner, i
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        sp, wake, kl = ctx.saved_tensors
        owner = ctx.owner
        if not owner.inject:
            return g, None, None, None, None, None
        parts = owner.inject_parts
        if parts is not None:  # only some of energy's gradients (e.g. the KL's alone, for a hypergradient)
            sp = sp if "sp" in parts else sp[:0]
            wake = wake if "wake" in parts else wake[:0]
            kl = kl if "kl" in parts else kl[:0]
        extra = wake.to(g.dtype) if wake.numel() else torch.zeros_like(g)
        if kl.numel():
            extra = extra + kl.to(g.dtype)
        if sp.numel():
            ns, ng = sp.float().norm(), g.float().norm()
            owner.share_stats.setdefault(ctx.i, []).append(ns / (ns + ng + 1e-30))
            extra = extra + sp.to(g.dtype)
        return g + extra, None, None, None, None, None


def paired_backward(loss: Tensor, energy: "ScanEnergy", params: list[Tensor]) -> tuple[list, list]:
    """One backward, two cotangents: the task loss's and energy's (record_injections must have been on in
    the forward). Returns (task grads, energy grads) per param, None where unused: the same numbers as a
    task-only backward plus an energy-only one (bend_proofs/one_backward_energy), in one traversal of
    the graph (autograd's batched gradients: each op's backward runs once on both cotangents)."""
    surrogate = sum((x * g.detach()).sum() for x, g in energy.injections) if energy.injections else None
    if surrogate is None:
        task = torch.autograd.grad(loss, params, allow_unused=True)
        return list(task), [None] * len(params)
    outs = torch.stack([loss, surrogate.to(loss.dtype)])
    both = torch.autograd.grad(outs, params, grad_outputs=torch.eye(2, device=loss.device, dtype=loss.dtype),
                               is_grads_batched=True, allow_unused=True)
    return [None if g is None else g[0] for g in both], [None if g is None else g[1] for g in both]


@dataclass
class ScanSite:
    module: nn.Module
    mean: float  # mean |h / scale| on ordinary input
    scale: float = 1.0
    cost: float = 0.03
    flat_tokens: bool = False  # the module outputs (tokens, n), e.g. the vision merger
    density: float | None = None  # the KL's target active share; None = measured on the first call
    # per-site calibration (history/tools/energy_calibrate.py; 1.0 / None = the shared dose): a neuron of mean
    # activity r x mean settles at energy decay_div * (1 - r / drive_mult), so drive_mult centres the
    # site's median neuron on the setpoint and decay_div sets the calm band's width (+-2 / decay_div)
    drive_mult: float = 1.0
    decay_div: float | None = None  # None = the energy's own decay_div
    cost_mult: float = 1.0
    wake: float = 1.0  # arousal: scales this site's dose like the dose itself (--wake-from-prediction)
    # per-neuron setpoints: each neuron's own long-run activity over the site mean (n,), clipped to a floor
    # and ceiling (actor_objective.apply_rates). Activity is read relative to it, so a neuron at its own
    # rate sits at the setpoint and only its own deviations move its energy (heterogeneous rates allowed:
    # a few busy neurons, most sparse); a fired or shut-off output is scaled back to the neuron's units.
    # None = one setpoint per site. (b * n,) instead: one vector per batch row, batch-major (an ensemble of
    # independent models in the batch, ScanEnergy.rows_independent).
    rate: Tensor | None = None
    # self-set per-neuron setpoints (no reference network): with rate_tau set, each neuron's setpoint follows
    # its own output activity (after energy, so forced firing counts; over the site mean) as a running
    # average with a time constant of rate_tau tokens, clipped to [rate_floor, rate_ceiling]. It starts at
    # the site setpoint (rate 1) and replaces `rate`. rate_tau should be far longer than the dose's
    # integration time, so energy still resists fast swings while each neuron settles at its own rate.
    # Updates only while ScanEnergy.adapt_rates is True, never on a checkpoint recompute. Not CUDA-graph
    # safe (a new tensor per call).
    rate_tau: float | None = None
    # what the self-set setpoint averages: "out" energy's output (forced firing counts, a shut-off counts as
    # silence),
    # "mixed" the output, except that an entry energy lowered (a shut-off) counts the neuron's own activity:
    # forced firing still counts, and a shut-off cannot hold its own setpoint down;
    # "blend" out + rate_blend x (mixed - out). "out" alone traps a neuron after a quiet stretch (a low
    # setpoint shuts it off, the shut-off reads as silence and holds the setpoint at its floor). RNN results:
    # EnergyWrapper docs/results/2026-12-19-energy-mixed-setpoints.md, 2026-12-20-energy-final-verify.md.
    rate_source: str = "mixed"
    # weight on "mixed" for rate_source "blend": a float, or (b,) one per batch row (rows_independent)
    rate_blend: float | Tensor = 0.0
    rate_floor: float = 0.1
    rate_ceiling: float = 10.0
    # layer level: a multiplier on the whole site's setpoints, () or (b,) (one per batch row when rows are
    # independent models), e.g. set by an outer controller on task loss. Scales the activity the setpoints
    # ask for (and a forced output), not the dose: drive stays cost x mean. None = 1. Must stay > 0.
    level: Tensor | None = None
    # dose multiplier per model (batch row), () or (b,): scales drive, cost, decay and exploration together
    # on top of ScanEnergy.set_dose, as set_dose(m, m) would for that row alone. None = 1. Must stay >= 0.
    dose_mult: Tensor | None = None
    # activation mean multiplier per model (batch row), () or (b,): that row's site mean is mean x mean_mult,
    # so it scales the drive and decay (the activity energy balances at), the KL's soft activity threshold and
    # the self-set setpoints' normalisation. Exploration noise stays as is (capped at 0.001 at any usual
    # dose). None = 1. Must stay > 0.
    mean_mult: Tensor | None = None
    # with ScanEnergy.wake_local: the parameters this site's wake gradient trains (e.g. the weight and bias of
    # the linear layer feeding the activation); the wake's backward stops at them, earlier layers get nothing
    local: list[Tensor] | None = None
    # per entry, the activity energy balances at, over the site mean: (b, t, n), set before each call (e.g. the
    # input each neuron should carry, column_encoder's energy_target). Multiplies drive and decay entry by
    # entry (as mean_mult does per row). Not with self-set or given rates (rate_tau, rate): the entry is the
    # setpoint. None = the site mean everywhere.
    entry_mean: Tensor | None = None
    # an entry's activity is paid for at the next token, against that token's drive: the neuron fires (a
    # prediction), then the input arrives and gives energy, then the setpoint difference is taken. The
    # setpoint error's gradient reaches the activity it paid for (token t - 1); the last token's activity is
    # paid for by no one.
    predictive: bool = False


class ScanEnergy:
    """Energy on module outputs (B, T, n), stepped over T, state per (batch row, neuron).

    The parts, their defaults and trade-offs are in `energy.py`'s module docstring. Here: forced
    fire and shut-off, the setpoint error (`reactivity`, checked by `check_reactivity`), and the wake
    gradient (`wake_gradient`, default energy.WAKE_GRADIENT) and both KLs (`precision`,
    `unit_precision`, default energy.PRECISION_DEFAULT), all added in the backward. No top-p ceiling (p = 1).

    The dose at multiplier m: cost = base*m_cost, drive = cost*mean*m_drive,
    exploration = min(0.001, base*mean/4)*m_noise, decay = drive/decay_div,
    as in NeuronEnergy. `set_dose` writes the per-site dose tensors in place.
    """

    def __init__(self, sites: list[ScanSite], decay_div: float = 40.0, batch: int = 1, col: int = 0):
        """col > 1: column-averaged energy. Each neuron keeps its own energy state and
        decision, but the change energy makes to its output (fired/shut value minus
        its own value) is averaged over its column of `col` contiguous neurons, so
        one silenced or forced neuron moves the column by 1/col. Sites whose width
        is not a multiple of col are left per-neuron."""
        self.sites, self.decay_div, self.batch, self.col = sites, decay_div, batch, col
        self.enabled = True
        # rows_independent: each batch row is a separate model (an ensemble of seeds run as one batch). The
        # unit KL takes each row's rates over the call's tokens instead of over tokens x rows, and the
        # setpoint error and both KLs are summed over rows instead of averaged, so every row gets the
        # gradient it would get alone. False: rows are samples of one model (the default).
        self.rows_independent = False
        self.adapt_rates = True  # self-set setpoints (ScanSite.rate_tau) follow activity while True
        self.seen_entries = 0  # entries seen since the last forced_share()
        # setpoint error (as energy.EnergyDynamics): with reactivity > 0 and grad enabled, each call adds
        # reactivity / 2 * sum over units of (c - cost * |x| - setpoint)^2, averaged over the call's
        # tokens (reactivity is per token: one setting at any window length), c = the energy before the
        # token's activity cost (detached); its gradient raises |x| of a neuron whose energy sits above
        # the setpoint (too quiet) and lowers it below (too busy). Read with aux_loss() after the forward.
        # On by default at energy.REACTIVITY_DEFAULT; 0 = off.
        self.reactivity, self.setpoint = REACTIVITY_DEFAULT, 1.0
        # energy.check_reactivity: warns above REACTIVITY_WARN, raises above this (None = no limit, for ablations)
        self.reactivity_limit: float | None = REACTIVITY_MAX
        self._reactivity_warned = False
        # wake gradient (energy.WAKE_GRADIENT): a forced-fired entry outputs a constant, so its neuron gets
        # no gradient from the task; this adds exactly wake_gradient * a fixed random sign there in the
        # backward (0 = off). Signs are per (site, neuron), fixed by wake_seed.
        self.wake_gradient = WAKE_GRADIENT
        self.wake_seed = 0
        # wake_resample: a fresh random sign for every fired entry (mean zero across fires: Adam, which rescales a
        # consistent push to a full step, averages it out instead of drifting) instead of a fixed sign per neuron
        self.wake_resample = False
        # wake_per_token: the wake gradient divided by the call's token count (t, or t x rows when rows are samples
        # of one model), as the setpoint error is. Per entry (False, the original) its strength relative to a
        # mean task loss grows with the batch: with many rows (e.g. one per image position) it swamps the task.
        self.wake_per_token = False
        self.wake_signs: list[Tensor | None] = [None] * len(sites)
        # wake_local: the wake gradient is not added in the backward; each call's (site, input, wake gradient)
        # goes to wake_pending, and local_wake_grads() backpropagates it to the site's `local` parameters only
        # (a local rule: no wake gradient through every earlier layer). Setpoint and KL are unchanged.
        self.wake_local = False
        self.wake_pending: list[tuple[int, Tensor, Tensor]] = []
        self.aux_terms: list[Tensor] = []
        # share_stats[site]: the setpoint's share |sp| / (|sp| + |g|) of the gradient at the site in this
        # step's backwards, g = everything else arriving there (setpoint_shares() reads them). Under Adam
        # the share, not r, decides a step's direction; a layer nothing else trains has share ~1 and is
        # moved by the setpoint alone (as intended: energy-driven exploration), at Adam's full step size
        self.share_stats: dict[int, list[Tensor]] = {}
        self.inject = True  # False: the backward adds no energy gradients (a second backward, _AddGrad)
        # a subset of {"sp", "wake", "kl"}: the backward adds only those of energy's gradients; None = all
        self.inject_parts: set[str] | None = None
        # True: no gradient is added in the backward; each call's input x and energy's gradient for it
        # (the inject_parts sum) go to self.injections instead, so the caller can backpropagate energy's
        # part as its own cotangent: sum((x * g).sum()) is a surrogate whose gradient is exactly energy's
        self.record_injections = False
        self.injections: list[tuple[Tensor, Tensor]] = []
        # KL weight per model (batch row, rows_independent), (b,): multiplies both KLs' gradient for that row
        # on top of precision (each row's KL terms touch only its own entries). None = 1. Must stay >= 0.
        self.precision_mult: Tensor | None = None
        # both KLs (energy.py's population_kl and unit_kl, shared with the sim), on a soft count: a kept
        # entry counts soft_active(|x| / (scale * mean)), a fired or held shut-off entry counts 1 with no
        # gradient (its output is a constant). Rows = tokens x batch rows, units = the site's neurons.
        # Gradient computed per call on the detached input and added in the backward. density: the site's
        # own active share on its first call (energy.py's guide: match the data's real activity), clamped
        # to DENSITY_RANGE, unless ScanSite.density sets it. 0 = off.
        self.precision = PRECISION_DEFAULT
        self.unit_precision: float | None = None  # None = precision (both KLs, as EnergyDynamics)
        self.densities: list[float | None] = [s.density for s in sites]
        self.kl_terms: list[Tensor] = []
        # trace_mode "share": trace[site] = share of each position's neurons forced or shut off;
        # "setpoint": mean over the position's neurons of |energy - setpoint| (energy after the
        # token's activity cost), the setpoint distance used as the energy reward
        self.trace_mode = "share"
        # effects False: energy still accumulates (states, traces, setpoint distances) but leaves the
        # module outputs unchanged, e.g. an actor that reads its energy (interoception) without the dose
        self.effects = True
        self.states: list[Tensor | None] = [None] * len(sites)
        self.doses: list[Tensor | None] = [None] * len(sites)
        self.fired: list[Tensor | None] = [None] * len(sites)  # running device counters
        self.intervened: list[Tensor | None] = [None] * len(sites)  # forced to fire or shut off
        self.mult = (1.0, 1.0, 1.0)
        # trace_sites: record, per call, the share of each position's neurons that energy
        # forced to fire or shut off (batch 1), in trace[site] (T,); None = off
        self.trace_sites: set[int] | None = None
        # trace_rows: also trace calls with several batch rows; trace[site] is then (T, B), one column per row
        # (e.g. one per world when a batch steps several independent worlds)
        self.trace_rows = False
        self.trace: dict[int, Tensor] = {}
        # trace_mode "setpoint" also keeps the signed gap, mean(energy - setpoint) per position: above 0 =
        # the site's neurons spend less than they charge (underactive, "groggy"), below 0 = overactive
        self.trace_signed: dict[int, Tensor] = {}
        # training mode (begin_step): each call restarts from the step's saved
        # state with the step's noise, so a checkpointed layer's recompute in
        # backward gives exactly the forward's output
        self.step_seed: int | None = None
        self.snapshots: list[Tensor | None] = [None] * len(sites)
        self.handles = [s.module.register_forward_hook(self._hook(i)) for i, s in enumerate(sites)]

    def _dose_values(self, site: ScanSite) -> list[float]:
        mc, mn, md = self.mult
        cost = site.cost * site.cost_mult * site.wake * mc
        drive = cost * site.mean * site.drive_mult * md
        expl = min(0.001, site.cost * site.mean / 4) * mn * site.wake  # wake scales the whole dose, noise too
        div = site.decay_div if site.decay_div is not None else self.decay_div
        decay = drive / div if div else 0.0
        return [drive, cost, decay, expl]

    def set_dose(self, cost_scale: float = 1.0, noise_scale: float = 1.0, drive_scale: float = 1.0) -> None:
        self.mult = (cost_scale, noise_scale, drive_scale)
        for i, site in enumerate(self.sites):
            if self.doses[i] is not None:
                self.doses[i].copy_(torch.tensor(self._dose_values(site)))

    def layer_distances(self, n_layers: int, groups: int = 8) -> list[float]:
        """Interoception: mean |energy - setpoint| over each group of layers' MLP (site l) and
        attention (site n_layers + l) neurons, from the current states (after the last token)."""
        per = n_layers // groups
        out = []
        for g in range(groups):
            vals = [float((self.states[i] - self.setpoint).abs().mean())
                    for l in range(g * per, (g + 1) * per) for i in (l, n_layers + l)
                    if i < len(self.states) and self.states[i] is not None]
            out.append(sum(vals) / len(vals) if vals else float(self.setpoint))
        return out

    def aux_loss(self) -> Tensor | None:
        """The setpoint error's value in this step's forward, for logging (None if off or empty).
        Its gradient is already added in the backward of every site the backward reaches."""
        return torch.stack(self.aux_terms).sum() if self.aux_terms else None

    def kl_loss(self) -> Tensor | None:
        """Both KLs' value in this step's forward, for logging (their gradient is added in the backward)."""
        return torch.stack(self.kl_terms).sum() if self.kl_terms else None

    def setpoint_shares(self) -> dict[int, float]:
        """Site -> the setpoint's share of the site's gradient, mean over this step's backwards
        (empty when the setpoint is off). Syncs."""
        return {i: float(torch.stack(v).mean()) for i, v in self.share_stats.items() if v}

    def begin_step(self, seed: int, at_rest: bool = True) -> None:
        """Training: start a step (one replayed window). at_rest: energy starts at 0."""
        self.aux_terms = []  # also drops terms a checkpointed recompute added during the last backward
        self.kl_terms = []
        self.share_stats = {}
        self.wake_pending = []
        self.step_seed = seed
        self.snapshots = [None] * len(self.sites)
        if at_rest:
            self.reset()

    def end_step(self) -> None:
        self.step_seed = None
        self.snapshots = [None] * len(self.sites)

    def reset(self) -> None:
        for st in self.states:
            if st is not None:
                st.zero_()

    def apply(self, i: int, h: Tensor) -> Tensor:
        """Energy of site i on h: (B, T, n), or (B, n) for one decode step."""
        site = self.sites[i]
        one_step = h.dim() == 2
        if one_step:
            h = h[:, None]
        b, t, n = h.shape
        if self.states[i] is None or self.states[i].numel() != b * n:
            self.states[i] = torch.zeros(b * n, device=h.device, dtype=torch.float32)  # at rest
            self.doses[i] = torch.tensor(self._dose_values(site), device=h.device, dtype=torch.float32)
            self.fired[i] = torch.zeros((), device=h.device, dtype=torch.float32)
            self.intervened[i] = torch.zeros((), device=h.device, dtype=torch.float32)
        x = h.transpose(0, 1).reshape(t, b * n)
        self.seen_entries += t * b * n
        rate = None
        if site.rate_tau is not None:
            assert 0.0 < site.rate_floor <= 1.0 <= site.rate_ceiling < float("inf"), \
                f"site {i}: self-set rate bounds must hold the start (1): {site.rate_floor}, {site.rate_ceiling}"
            k = b * n if self.rows_independent else n
            if site.rate is None or site.rate.numel() != k:
                site.rate = torch.ones(k, device=h.device, dtype=torch.float32)  # start at the site setpoint
        if site.rate is not None:
            if site.rate.device != x.device:  # once, on the first (eager) call: no host copy under CUDA graph capture
                site.rate = site.rate.to(x.device)
            rate = site.rate.to(dtype=x.dtype)
            if rate.numel() != b * n:
                assert rate.numel() == n, f"site {i}: rate has {rate.numel()} entries, expected {n} or {b * n}"
                rate = rate.repeat(b)  # (b * n,), rows are batch-major
        lvl = None
        if site.level is not None:
            lvl = site.level.to(device=x.device, dtype=x.dtype).reshape(-1)
            assert lvl.numel() in (1, b), f"site {i}: level has {lvl.numel()} entries, expected 1 or {b}"
            lvl = lvl.repeat_interleave(n) if lvl.numel() == b else lvl.expand(b * n)
            rate = lvl if rate is None else rate * lvl
        if rate is not None:
            x = x / rate
        em = None
        if site.entry_mean is not None:
            assert rate is None, f"site {i}: entry_mean replaces per-neuron rates (rate, rate_tau)"
            assert site.entry_mean.shape == (b, t, n), (tuple(site.entry_mean.shape), (b, t, n))
            em = site.entry_mean.detach().float().transpose(0, 1).reshape(t, b * n)
        dose = self.doses[i]
        if site.dose_mult is not None:
            dm = site.dose_mult.to(device=x.device, dtype=torch.float32).reshape(-1)
            assert dm.numel() in (1, b), f"site {i}: dose_mult has {dm.numel()} entries, expected 1 or {b}"
            dm = dm.repeat_interleave(n) if dm.numel() == b else dm.expand(b * n)
            dose = dose[:, None] * dm[None, :]  # (4, b * n)
        mm = None
        if site.mean_mult is not None:
            mm = site.mean_mult.to(device=x.device, dtype=torch.float32).reshape(-1)
            assert mm.numel() in (1, b), f"site {i}: mean_mult has {mm.numel()} entries, expected 1 or {b}"
            mm = mm.repeat_interleave(n) if mm.numel() == b else mm.expand(b * n)
            on = torch.tensor([1.0, 0.0, 1.0, 0.0], device=x.device)[:, None]  # drive and decay only
            dose = (dose if dose.dim() == 2 else dose[:, None]) * (1 + on * (mm[None, :] - 1))
        recompute = False
        if self.step_seed is None:
            noise = torch.randn(t, b * n, device=h.device, dtype=torch.float32)
        else:
            if self.snapshots[i] is None:
                self.snapshots[i] = self.states[i].clone()
            else:
                self.states[i].copy_(self.snapshots[i])
                recompute = True
            gen = torch.Generator(device=h.device).manual_seed(self.step_seed * 1000 + i)
            noise = torch.randn(t, b * n, device=h.device, dtype=torch.float32, generator=gen)
        tracing = (self.trace_sites is not None and i in self.trace_sites and (b == 1 or self.trace_rows)
                   and not one_step)
        grad_on = torch.is_grad_enabled() and x.requires_grad
        want_aux = self.reactivity > 0 and grad_on
        want_wake = self.wake_gradient > 0 and grad_on and self.effects
        u_prec = self.precision if self.unit_precision is None else self.unit_precision
        want_kl = (self.precision > 0 or u_prec > 0) and grad_on and self.effects
        if want_aux:
            check_reactivity(self.reactivity, self.reactivity_limit, f"ScanEnergy site {i}", warn=not self._reactivity_warned)
            self._reactivity_warned = self._reactivity_warned or self.reactivity > REACTIVITY_WARN
        want_c = want_aux or want_wake or (tracing and self.trace_mode == "setpoint")
        c = None
        if want_c:
            gate, const, c = energy_scan(x.detach(), self.states[i], noise, dose, site.scale, want_c=True,
                                         entry_mean=em, predictive=site.predictive)
            cost = dose[1]
            sp_g = wake_g = x.new_zeros(0, dtype=torch.float32)
            xs = (x.detach().float() / site.scale).abs()
            if want_aux:
                # energy's setpoint error reactivity/2 * (c - cost*|x| - setpoint)^2: its gradient wrt x,
                # added in the backward (no graph kept); the value is kept for logging only. predictive: token
                # t's energy pays for token t - 1's activity, so the gradient lands one token earlier
                if site.predictive:
                    dev = c[1:] - cost * xs[:-1] - self.setpoint
                else:
                    dev = c - cost * xs - self.setpoint
                # per token: the sum over tokens becomes a mean (per row when rows are separate models)
                r_tok = self.reactivity / (t if self.rows_independent else t * b)
                self.aux_terms.append((r_tok / 2 * dev.pow(2).sum()).detach())
                sign = torch.sign(x.detach().float())
                if site.predictive:
                    sp_g = torch.zeros_like(xs)
                    sp_g[:-1] = r_tok * dev * (-cost * sign[:-1] / site.scale)
                else:
                    sp_g = r_tok * dev * (-cost * sign / site.scale)
            if want_wake:
                xa = torch.where(xs > ACTIVATION_THRESHOLD, xs, torch.zeros_like(xs))
                if site.predictive:
                    xa = torch.cat([torch.zeros_like(xa[:1]), xa[:-1]])
                fired = (c - cost * xa) >= 2.0
                if self.wake_signs[i] is None or self.wake_signs[i].numel() != b * n:
                    gen = torch.Generator().manual_seed(self.wake_seed * 1_000_003 + i)
                    self.wake_signs[i] = (torch.randint(0, 2, (b * n,), generator=gen) * 2 - 1).float().to(x.device)
                w_size = self.wake_gradient / ((t if self.rows_independent else t * b) if self.wake_per_token else 1)
                if self.wake_resample:
                    signs = torch.randint(0, 2, fired.shape, device=x.device).float() * 2 - 1
                    wake_g = w_size * fired.float() * signs
                else:
                    wake_g = w_size * fired.float() * self.wake_signs[i]
                if self.wake_local:
                    assert site.local, f"wake_local: site {i} has no local parameters (ScanSite.local)"
                    self.wake_pending.append((i, x, wake_g))
                    wake_g = x.new_zeros(0, dtype=torch.float32)
            if sp_g.numel() or wake_g.numel():
                x = self._add_grad(x, sp_g, wake_g, x.new_zeros(0, dtype=torch.float32), i)
        else:
            gate, const = energy_scan(x.detach(), self.states[i], noise, dose, site.scale, entry_mean=em,
                                      predictive=site.predictive)
        if want_kl:
            kl_g = self._kl_grad(i, x.detach(), gate, const, t, b, n, mm)
            x = self._add_grad(x, x.new_zeros(0, dtype=torch.float32), x.new_zeros(0, dtype=torch.float32), kl_g, i)
        if not self.effects:
            out = x
        elif self.col > 1 and n % self.col == 0:
            delta = x * (gate - 1) + const  # energy's change to each neuron's output
            out = x + delta.reshape(t, b * n // self.col, self.col).mean(-1, keepdim=True).expand(
                t, b * n // self.col, self.col).reshape(t, b * n)
        else:
            out = x * gate + const
        if rate is not None:
            out = out * rate  # back to the neuron's own units
        if site.rate_tau is not None and self.adapt_rates and not recompute:
            # running average of each neuron's activity (rate_source) over the site mean, t tokens at once; a new
            # tensor (the old one is saved for this call's backward)
            assert site.rate_source in ("out", "mixed", "blend"), site.rate_source  # "in" removed 2026-12-20
            own = x if rate is None else x * rate
            act = (out.detach().float() / site.scale).abs()
            if site.rate_source in ("mixed", "blend"):
                own_a = (own.detach().float() / site.scale).abs()
                mixed = torch.where(gate == 0, torch.maximum(act, own_a), act)
                if site.rate_source == "mixed":
                    act = mixed
                else:
                    w = site.rate_blend
                    if isinstance(w, Tensor) and w.numel() > 1:
                        assert w.numel() == b, (w.shape, b)
                        w = w.to(act.device, torch.float32).repeat_interleave(n)
                    act = act + w * (mixed - act)
            if lvl is not None:
                act = act / lvl.float()  # the setpoints are relative to the level
            act = act.mean(0) / site.mean
            if mm is not None:
                act = act / mm
            if site.rate.numel() == n and b > 1:
                act = act.view(b, n).mean(0)
            alpha = 1.0 - (1.0 - 1.0 / site.rate_tau) ** t
            site.rate = (site.rate * (1.0 - alpha) + alpha * act).clamp(site.rate_floor, site.rate_ceiling)
        self.fired[i].add_((gate == 0).sum())
        # forced to fire (const 2) or shut off while active; a held shut-off has const 0, so the
        # gate and the activity tell it apart from the dead zone
        hit = (const != 0) | ((gate == 0) & (x.detach().abs() / site.scale > ACTIVATION_THRESHOLD))
        self.intervened[i].add_(hit.sum())
        if tracing:
            if self.trace_mode == "setpoint":
                # energy after the token's activity cost, before the fire / shut-off reset
                e_after = c - dose[1] * (x.detach().float() / site.scale).abs()
                gap = (e_after - self.setpoint).reshape(t, b, n)
                self.trace[i], self.trace_signed[i] = gap.abs().mean(-1), gap.mean(-1)
                if b == 1:  # (T,), as before trace_rows
                    self.trace_signed[i] = self.trace_signed[i][:, 0]
            else:
                self.trace[i] = hit.float().reshape(t, b, n).mean(-1).detach()
            if b == 1:
                self.trace[i] = self.trace[i][:, 0]
        out = out.reshape(t, b, n).transpose(0, 1)
        return out[:, 0] if one_step else out

    def local_wake_grads(self, params: list[Tensor]) -> list[Tensor | None]:
        """wake_local: the wake gradients recorded since the last call, each backpropagated to its site's
        `local` parameters only, summed per parameter; aligned with params (None where none). Keeps the graph
        (retain_graph): call after the forward, before the step's other backwards. Clears the record."""
        pending, self.wake_pending = self.wake_pending, []
        index = {id(p): k for k, p in enumerate(params)}
        out: list[Tensor | None] = [None] * len(params)
        for i, x, g in pending:
            local = self.sites[i].local
            grads = torch.autograd.grad(x, local, g.to(x.dtype), retain_graph=True, allow_unused=True)
            for p, gp in zip(local, grads):
                k = index.get(id(p))
                if gp is not None and k is not None:
                    out[k] = gp if out[k] is None else out[k] + gp
        return out

    def _add_grad(self, x: Tensor, sp: Tensor, wake: Tensor, kl: Tensor, i: int) -> Tensor:
        if not self.record_injections:
            return _AddGrad.apply(x, sp, wake, kl, self, i)
        parts = self.inject_parts
        g = None
        for name, part in (("sp", sp), ("wake", wake), ("kl", kl)):
            if part.numel() and (parts is None or name in parts):
                g = part.to(x.dtype) if g is None else g + part.to(x.dtype)
        if g is not None:
            self.injections.append((x, g))
        return x

    def _kl_grad(self, i: int, x: Tensor, gate: Tensor, const: Tensor, t: int, b: int, n: int,
                 mm: Tensor | None = None) -> Tensor:
        """Both KLs on this call's soft count, their value kept in kl_terms; returns d KL / d x."""
        site = self.sites[i]
        u_prec = self.precision if self.unit_precision is None else self.unit_precision
        # its own small graph, with plain saved tensors: inside a non-reentrant checkpointed layer the
        # checkpoint's saved-tensor hooks would otherwise pack this graph too, and autograd.grad here
        # would recompute the whole layer (OOM on the trainer's first trained step)
        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda v: v, lambda v: v):
            xs = x.float().requires_grad_(True)
            mean = site.mean if mm is None else site.mean * mm.to(xs.dtype)  # (b * n,) per row
            soft = soft_active(xs.abs() / (site.scale * mean), KL_THRESHOLD, KL_WIDTH)
            act = (soft * gate.float() + (const != 0).float()).reshape(t, b, n).reshape(t * b, n)
            if self.densities[i] is None:
                lo, hi = DENSITY_RANGE
                self.densities[i] = min(max(float(act.detach().mean()), lo), hi)
            d = self.densities[i]
            kl = act.sum() * 0
            if self.rows_independent:  # per model, summed over models
                if self.precision > 0:
                    kl = kl + self.precision * b * population_kl(act, d)  # mean over t * b rows, times b
                if u_prec > 0:
                    rates = act.reshape(t, b, n).mean(0)  # (b, n): each model's units over its tokens
                    kl = kl + u_prec * kl_bernoulli(rates, d).mean(-1).sum()
            else:
                if self.precision > 0:
                    kl = kl + self.precision * population_kl(act, d)
                if u_prec > 0:
                    kl = kl + u_prec * unit_kl(act, d)
            (g,) = torch.autograd.grad(kl, xs)
        self.kl_terms.append(kl.detach())
        if self.precision_mult is not None:
            pm = self.precision_mult.to(device=g.device, dtype=g.dtype).reshape(-1)
            assert pm.numel() in (1, b), f"precision_mult has {pm.numel()} entries, expected 1 or {b}"
            g = g * (pm.repeat_interleave(n) if pm.numel() == b else pm)
        return g

    def _hook(self, i: int):
        def hook(_module, _args, output):
            if not self.enabled:
                return None
            h = output[0] if isinstance(output, tuple) else output
            if self.sites[i].flat_tokens and h.dim() == 2:
                out = self.apply(i, h[None])[0]
            else:
                out = self.apply(i, h)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        return hook

    def site_index(self, module: nn.Module) -> int | None:
        for i, s in enumerate(self.sites):
            if s.module is module:
                return i
        return None

    def load_states(self, states: list, device) -> None:
        """Start from saved states (e.g. the actor's, `snapshot_states`) instead of
        rest; entries that are None or of the wrong size are left as they are."""
        for i, st in enumerate(states):
            if st is None:
                continue
            self.states[i] = st.to(device=device, dtype=torch.float32).clone()
            self.doses[i] = torch.tensor(self._dose_values(self.sites[i]), device=device, dtype=torch.float32)
            self.fired[i] = torch.zeros((), device=device, dtype=torch.float32)
            self.intervened[i] = torch.zeros((), device=device, dtype=torch.float32)

    def snapshot_states(self) -> list:
        """The current states on the CPU, for load_states."""
        return [None if st is None else st.detach().cpu().clone() for st in self.states]

    def forced_share(self) -> float:
        """Share of the entries seen since the last call that energy forced to fire or shut off. Syncs."""
        total = sum(float(f) for f in self.intervened if f is not None)
        for f in self.intervened:
            if f is not None:
                f.zero_()
        seen, self.seen_entries = self.seen_entries, 0
        return total / seen if seen else 0.0

    def intervened_count(self) -> float:
        """Entries forced to fire or shut off since the last call. Syncs."""
        total = sum(float(f) for f in self.intervened if f is not None)
        for f in self.intervened:
            if f is not None:
                f.zero_()
        return total

    def changed_count(self) -> float:
        """Entries changed (fired, shut off or dead-zoned) since the last call. Syncs."""
        total = sum(float(f) for f in self.fired if f is not None)
        for f in self.fired:
            if f is not None:
                f.zero_()
        return total

    def remove(self) -> None:
        for hd in self.handles:
            hd.remove()
