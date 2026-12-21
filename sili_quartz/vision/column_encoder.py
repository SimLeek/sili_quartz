"""A small Qwen3.5 vision tower, zero- or random-init, trained by column-average next-input prediction.

The encoder is transformers' `Qwen3_5VisionModel` (a ViT: one patch convolution over `temporal` frames,
`depth` blocks, then a 2 x 2 merger), at a small width. Nothing pretrained.

Columns (bend_proofs/column_input_prediction): the layers are cut into chunks of `chunk` blocks; at every
token the chunk's block outputs are averaged (a column across depth), and each group of `group` contiguous
neurons of that average carries one predicted value of the NEXT frame at the token's own x, y: its patch,
average-pooled to `out_px` x `out_px`, values ordered channel-major (R block, G block, B block), so R/G/B
sit on contiguous neuron ranges. The merger's output is one more column, predicting its 2 x 2-patch region
pooled to the same `out_px`. The target is the raw next frame, never the encoder's own output (law 1: that
has a trivial minimiser), and several neurons carry each value (laws 3-5: one neuron per value becomes a
copy neuron). Copy (the current frame, pooled the same way) is the baseline.

Defaults (UCF101, 20-min runs, 2026-12-21, docs/results/2026-12-21-column-encoder.md): the loss is plain
squared error, every token weighted the same (column_loss weight_from "uniform"), and the input (that
current frame, pooled the same way) is one more member of every column's average, beside the chunk's blocks
(the merger column: beside the merger) (input_member). Uniform needs nothing but the frames, so it works in
every setup, and it is the only setting that ties copy on all tokens (error 0.99 x copy's; on still tokens
0.002 against copy's 0.0001). It is not the best readout. Opt-in alternatives, kept for when the readout
(the action class read linearly from the merged tokens, what later models get) has to be pushed; each
raised the readout while the prediction eval got worse:

- weight_from "target", floor 1.0 (weight = copy's error against the next frame over its mean + floor):
  readout 16.5% against uniform's 13.0%, but all-token error 1.6 x copy's (still tokens 0.012). The weight
  reads the target, so its optimum is biased toward "it changed" at every floor (bend_proofs/
  column_input_prediction laws 12-14); and the target's change is not available in every setup. Floor
  0.1: readout 15.2%, error 2.8 x copy's (still tokens 0.034).
- weight_from "input" (the change t - 1 -> t, known before the target, unbiased: law 15): readout 14.1%
  (floor 0.1) / 13.8% (floor 1.0), error 1.28 / 1.11 x copy's.
- input_member False: the columns are the blocks alone (readout 14.3% with target weighting floor 0.1).
- input_skip (input_member off): the input added to the average, prediction = copy + average. Better
  plain prediction than the member (merger 1.28 against 1.76 x copy's at the same step) but readout 12.0%
  against 15.2% (target weighting floor 0.1): the blocks only carry the change.
- EncoderSpec width 384, group 8 (8 neurons per value): readout 15.9% vs 15.2%, at twice the width and two
  thirds the steps; not worth it.

Token order follows the Qwen processor: (t, h / merge, w / merge, merge, merge), so the merger's 2 x 2 groups
are 4 consecutive tokens and the model's position ids and interpolation apply unchanged.

Energy (sili_quartz.energy.energy_scan.ScanEnergy, the version tested in EnergyWrapper): one site per MLP
activation and on the merger's activation, run per spatial position across frames (each (clip, token
position) is a batch row stepped over the sequence's frames), with no reference model: site mean = the
activation mean E|gelu(z)|, z ~ N(0, 1); self-set setpoints (rate_tau 1e3, bounds [0.1, 10], "mixed"); KL
density at DENSITY_RANGE's ceiling; dose 0.33.

Zero init: every Linear / Conv weight and bias and the position embedding at 0, norm weights 1. Then every
activation is 0 and only energy's forced firing breaks the symmetry. Random init: LeCun normal (std
1 / sqrt(fan_in)) on every Linear / Conv, biases 0, so pre-activations sit near unit variance, the operating
point the activation mean assumes (transformers' std 0.02 left activity far below it: energy read every
neuron as too quiet and forced it). stagger: each neuron's energy starts uniform in [0, 2) instead of 0, so a
zero-init layer does not charge and fire all at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sili_quartz.energy.energy import WAKE_GRADIENT
from sili_quartz.energy.energy_scan import DENSITY_RANGE, ScanEnergy, ScanSite


@dataclass
class EncoderSpec:
    frame: int = 64       # square frames, pixels
    patch: int = 8        # pixels per patch side
    temporal: int = 2     # frames per patch (the token sees frames t-1, t; it predicts t+1)
    width: int = 192      # hidden size
    depth: int = 6        # blocks
    heads: int = 3
    mlp: int = 768        # MLP width
    merge: int = 2        # spatial merge (2 x 2 patches into one merged token)
    out: int = 192        # merger output width
    chunk: int = 2        # blocks per column chunk
    out_px: int = 4       # predicted patch side after pooling
    group: int = 4        # neurons per predicted value

    @property
    def grid(self) -> int:
        return self.frame // self.patch

    @property
    def values(self) -> int:
        return 3 * self.out_px * self.out_px

    def check(self) -> None:
        assert self.frame % (self.patch * self.merge) == 0
        assert self.depth % self.chunk == 0
        assert self.patch % self.out_px == 0 and (self.patch * self.merge) % self.out_px == 0
        assert self.width == self.values * self.group, \
            f"width {self.width} must be values {self.values} x group {self.group}"
        assert self.out % self.values == 0 and self.out // self.values >= 2, "merger column: >= 2 neurons per value"
        assert self.group >= 2, "one neuron per value is a copy neuron (bend_proofs/column_input_prediction law 3)"


def vision_config(spec: EncoderSpec):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

    spec.check()
    return Qwen3_5VisionConfig(
        depth=spec.depth, hidden_size=spec.width, hidden_act="gelu_pytorch_tanh", intermediate_size=spec.mlp,
        num_heads=spec.heads, in_channels=3, patch_size=spec.patch, spatial_merge_size=spec.merge,
        temporal_patch_size=spec.temporal, out_hidden_size=spec.out, num_position_embeddings=spec.grid ** 2,
        deepstack_visual_indexes=[])


def zero_init_(model: nn.Module) -> None:
    """Every Linear / Conv weight and bias and every embedding at 0; norm weights 1, norm biases 0."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Embedding)):
                m.weight.zero_()
                if getattr(m, "bias", None) is not None:
                    m.bias.zero_()
            elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)) or "Norm" in type(m).__name__:
                if getattr(m, "weight", None) is not None:
                    m.weight.fill_(1.0)
                if getattr(m, "bias", None) is not None:
                    m.bias.zero_()


def lecun_init_(model: nn.Module) -> None:
    """LeCun normal on every Linear / Conv weight (std 1 / sqrt(fan_in)), biases 0."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                fan_in = m.weight[0].numel()
                m.weight.normal_(0.0, fan_in ** -0.5)
                if m.bias is not None:
                    m.bias.zero_()


def build_encoder(spec: EncoderSpec, init: str, seed: int = 0) -> nn.Module:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    assert init in ("random", "zero"), init
    torch.manual_seed(seed)
    model = Qwen3_5VisionModel._from_config(vision_config(spec), attn_implementation="sdpa")
    if init == "zero":
        zero_init_(model)
    else:
        lecun_init_(model)
    return model.float()


# --- tokens -------------------------------------------------------------------------------------------------


def patchify(frames: Tensor, spec: EncoderSpec) -> Tensor:
    """frames (N, temporal, 3, H, W) in [-1, 1] -> tokens (N * grid^2, 3 * temporal * patch^2), in the Qwen
    processor's order per sample: (h / m, w / m, m, m), each token's vector (c, t, py, px)."""
    n, tp, c, h, w = frames.shape
    p, m = spec.patch, spec.merge
    gh, gw = h // p, w // p
    x = frames.reshape(n, tp, c, gh // m, m, p, gw // m, m, p)
    # -> n, gh/m, gw/m, m(h), m(w), c, tp, p(y), p(x)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(n * gh * gw, c * tp * p * p)


def patch_targets(frame: Tensor, spec: EncoderSpec, region: int) -> Tensor:
    """frame (N, 3, H, W) -> per token (N * tokens, 3 * out_px^2), each region x region block (region = patch
    for the block columns, patch * merge for the merger column) average-pooled to out_px, channel-major. Token
    order matches patchify (region = patch) or the merger's tokens (region = patch * merge)."""
    n, c, h, w = frame.shape
    k = region // spec.out_px
    pooled = F.avg_pool2d(frame, k)  # (N, 3, H / k, W / k)
    q = spec.out_px
    gh, gw = h // region, w // region
    if region == spec.patch:
        m = spec.merge
        x = pooled.reshape(n, c, gh // m, m, q, gw // m, m, q).permute(0, 2, 5, 3, 6, 1, 4, 7)
    else:
        x = pooled.reshape(n, c, gh, q, gw, q).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(-1, c * q * q)


# --- energy per spatial position across frames ----------------------------------------------------------


class _PositionRows(nn.Module):
    """Wraps an activation: its output (B * L * P, n), tokens in (clip, frame, position) order, is shown to the
    energy site as (B * P, L, n), one row per (clip, position) stepped over the L frames, then put back.

    Local wake (wake > 0, `fc` the linear layer before the activation): at every entry energy forced to fire,
    a gradient of wake x a fixed random sign per neuron on the activation's output, applied to `fc`'s weight
    and bias only (its input detached), instead of ScanEnergy's wake gradient, which backpropagates through
    every earlier layer. Collected as a surrogate in `self.wake_terms`; add their sum to the loss."""

    def __init__(self, act: nn.Module, per_frame: int):
        super().__init__()
        self.act, self.site, self.per_frame = act, nn.Identity(), per_frame
        self.shape: tuple[int, int] | None = None  # (B, L), set before each forward
        self.__dict__["fc"] = None  # the linear before the activation; not a submodule (no duplicate state_dict keys)
        self.wake, self.signs, self.fc_in = 0.0, None, None
        self.resample = False  # a fresh random sign per fired entry instead of a fixed one per neuron
        self.wake_terms: list[Tensor] = []

    def forward(self, x: Tensor) -> Tensor:
        y = self.act(x)
        assert self.shape is not None, "set the (clips, frames) shape before the forward"
        b, l = self.shape
        n = y.shape[-1]
        y = y.reshape(b, l, self.per_frame, n).transpose(1, 2).reshape(b * self.per_frame, l, n)
        z = self.site(y)
        if self.wake > 0 and torch.is_grad_enabled() and self.fc_in is not None:
            # energy raised the entry: only a forced fire does (shut-off outputs <= 0); a margin, because the
            # self-set setpoints' divide and multiply leave roundoff on every entry
            fired = z > y + 1e-3
            if bool(fired.any()):
                if self.resample:
                    signs = torch.randint(0, 2, fired.shape, device=z.device).float() * 2 - 1
                else:
                    if self.signs is None or self.signs.numel() != n:
                        g = torch.Generator(device="cpu").manual_seed(777 + n)
                        self.signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(z.device)
                    signs = self.signs
                push = (fired.float() * signs * self.wake).reshape(b, self.per_frame, l, n).transpose(1, 2)
                local = self.act(F.linear(self.fc_in.detach(), self.fc.weight, self.fc.bias))
                self.wake_terms.append((local * push.reshape(-1, n)).sum())
        return z.reshape(b, self.per_frame, l, n).transpose(1, 2).reshape(-1, n)


def activation_mean_gelu_tanh() -> float:
    """E|gelu_tanh(z)|, z ~ N(0, 1): the layer's mean activity at a unit-variance operating point (no
    reference network)."""
    z = torch.linspace(-12, 12, 200_001, dtype=torch.float64)
    w = torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    g = F.gelu(z, approximate="tanh")
    return float((g.abs() * w).sum() * (z[1] - z[0]))


def attach_energy(model: nn.Module, spec: EncoderSpec, dose: float = 0.33, rate_tau: float = 1e3,
                  local_wake: bool = False, wake_resample: bool = False, wake_per_token: bool = False) -> ScanEnergy:
    """ScanEnergy on every block's MLP activation and on the merger's, per spatial position across frames.
    local_wake: ScanEnergy's own wake gradient off, the local one (_PositionRows) on instead."""
    mean = activation_mean_gelu_tanh()
    wrappers = []
    for blk in model.blocks:
        blk.mlp.act_fn = _PositionRows(blk.mlp.act_fn, spec.grid ** 2)
        blk.mlp.act_fn.__dict__["fc"] = blk.mlp.linear_fc1
        wrappers.append(blk.mlp.act_fn)
    model.merger.act_fn = _PositionRows(model.merger.act_fn, (spec.grid // spec.merge) ** 2)
    model.merger.act_fn.__dict__["fc"] = model.merger.linear_fc1
    wrappers.append(model.merger.act_fn)
    sites = [ScanSite(w.site, mean=mean, density=DENSITY_RANGE[1]) for w in wrappers]
    for w, st in zip(wrappers, sites):
        w.site_ref = st
        w.resample = wake_resample
        if local_wake:
            w.wake = WAKE_GRADIENT
            w.fc.register_forward_pre_hook(lambda _m, inp, w=w: setattr(w, "fc_in", inp[0]))
    energy = ScanEnergy(sites)
    for s in sites:
        s.drive_mult = energy.decay_div / (energy.decay_div - 1)
        s.rate_tau, s.rate_floor, s.rate_ceiling, s.rate_source = rate_tau, 0.1, 10.0, "mixed"
    energy.set_dose(cost_scale=dose, noise_scale=dose)
    energy.wake_resample, energy.wake_per_token = wake_resample, wake_per_token
    if local_wake:
        energy.inject_parts = {"sp", "kl"}
    energy.wrappers = wrappers
    return energy


def set_energy_shape(energy: ScanEnergy | None, clips: int, frames: int) -> None:
    if energy is not None:
        for w in energy.wrappers:
            w.shape = (clips, frames)


def clear_energy_logs(energy: ScanEnergy | None) -> None:
    """Drop the per-step logging lists (setpoint error, KL, setpoint shares, local wake terms) without
    begin_step, which would also fix the noise seed and snapshot states for recompute: call once per step."""
    if energy is not None:
        energy.aux_terms, energy.kl_terms, energy.share_stats, energy.injections = [], [], {}, []
        for w in energy.wrappers:
            w.wake_terms = []


def wake_loss(energy: ScanEnergy | None) -> Tensor | float:
    """The local wake surrogates of this step's forwards (0 without local wake)."""
    if energy is None:
        return 0.0
    terms = [t for w in energy.wrappers for t in w.wake_terms]
    return torch.stack(terms).sum() if terms else 0.0


# --- forward with columns ---------------------------------------------------------------------------------


class ColumnEncoder(nn.Module):
    """The vision tower and its column readouts. forward(frames) -> (merged tokens, [column predictions])."""

    def __init__(self, spec: EncoderSpec, init: str, seed: int = 0, energy: bool = True, dose: float = 0.33,
                 stagger: bool = False, local_wake: bool = False, wake_resample: bool = False,
                 wake_per_token: bool = False, input_member: bool = True, input_skip: bool = False):
        super().__init__()
        self.spec, self.init, self.stagger, self._staggered = spec, init, stagger, False
        assert not (input_member and input_skip), "one way to add the input: input_skip needs input_member False"
        self.input_member, self.input_skip = input_member, input_skip
        self.model = build_encoder(spec, init, seed)
        self.energy = (attach_energy(self.model, spec, dose, local_wake=local_wake, wake_resample=wake_resample,
                                     wake_per_token=wake_per_token) if energy else None)
        self._outs: list[Tensor] = []
        for blk in self.model.blocks:
            blk.register_forward_hook(lambda _m, _i, out: self._outs.append(out[0] if isinstance(out, tuple) else out))

    def forward(self, clips: Tensor) -> tuple[Tensor, list[Tensor]]:
        """clips (B, L, 3, H, W) in [-1, 1]. Each of the L - temporal + 1 windows of `temporal` frames is one
        image (grid (1, g, g)). Returns the merged tokens (B * W * (g / m)^2, out) and per column (chunks, then
        the merger) its predicted values (tokens, values), W = L - temporal + 1 windows."""
        s = self.spec
        b, l = clips.shape[:2]
        wins = l - s.temporal + 1
        win = torch.stack([clips[:, i:i + s.temporal] for i in range(wins)], 1)  # (B, W, temporal, 3, H, W)
        tokens = patchify(win.reshape(b * wins, s.temporal, 3, s.frame, s.frame), s)
        grid = torch.tensor([[1, s.grid, s.grid]] * (b * wins), device=clips.device)
        set_energy_shape(self.energy, b, wins)
        self._outs = []
        out = self.model(tokens, grid_thw=grid)
        if self.stagger and self.energy is not None and not self._staggered:  # states exist after the first call
            g = torch.Generator(device="cpu").manual_seed(4242)
            for st in self.energy.states:
                st.copy_(torch.rand(st.shape, generator=g) * 2.0)
            self._staggered = True
        merged = out.pooler_output
        cols = []
        for c in range(s.depth // s.chunk):
            avg = torch.stack(self._outs[c * s.chunk:(c + 1) * s.chunk]).mean(0)
            cols.append(avg.reshape(avg.shape[0], s.values, s.group).mean(-1))
        g_out = s.out // s.values
        cols.append(merged.reshape(merged.shape[0], s.values, g_out).mean(-1))
        if self.input_skip:
            # the input added to every column's average: a silent column predicts copy exactly, so the
            # blocks only carry the change
            cur = win[:, :, s.temporal - 1].reshape(b * wins, 3, s.frame, s.frame)
            inp = patch_targets(cur, s, s.patch)
            cols[:-1] = [col + inp for col in cols[:-1]]
            cols[-1] = cols[-1] + patch_targets(cur, s, s.patch * s.merge)
        if self.input_member:
            # the input is one more member of every column's average: the window's last frame, pooled like
            # the target, on each of the value's neurons (so a column whose blocks output 0 predicts copy / k)
            cur = win[:, :, s.temporal - 1].reshape(b * wins, 3, s.frame, s.frame)
            inp = patch_targets(cur, s, s.patch)
            k = s.chunk + 1
            cols[:-1] = [(col * s.chunk + inp) / k for col in cols[:-1]]
            cols[-1] = (cols[-1] + patch_targets(cur, s, s.patch * s.merge)) / 2
        self._outs = []
        return merged, cols


def column_loss(enc: ColumnEncoder, clips: Tensor, floor: float = 0.1,
                weight_from: str = "uniform") -> tuple[Tensor, dict]:
    """Next-frame prediction from every window but the last: window ending at frame t predicts frame t + 1.
    Squared error per token. weight_from "uniform" (default): every token weighs the same (floor unused).
    Otherwise weighted by the token's change over its mean + floor (see the module docstring for what each
    did to readout and prediction). weight_from "target":
    the change t -> t + 1 (copy's error), which reads the target and biases the optimum toward change
    (bend_proofs/column_input_prediction laws 12-14); "input": the change t - 1 -> t, known before the
    target (law 15: unbiased). Returns (loss, stats): per column the unweighted prediction error over
    copy's (below 1 = better than copy) and the error weighted by the target's change (floor 0.1 in stats
    whatever the training weight, so runs stay comparable)."""
    assert weight_from in ("uniform", "target", "input")
    s = enc.spec
    b, l = clips.shape[:2]
    wins = l - s.temporal + 1
    _, cols = enc(clips)
    nxt = clips[:, s.temporal:]            # frames t + 1 for windows 0 .. wins - 2
    cur = clips[:, s.temporal - 1:l - 1]   # frames t (copy)
    prev = clips[:, s.temporal - 2:l - 2]  # frames t - 1 (the window's first frame; temporal >= 2)
    n_used = wins - 1
    total, stats = 0.0, {}
    regions = [s.patch] * (len(cols) - 1) + [s.patch * s.merge]
    for i, (col, region) in enumerate(zip(cols, regions)):
        per_win = col.shape[0] // (b * wins)
        pred = col.reshape(b, wins, per_win, -1)[:, :n_used].reshape(-1, s.values)
        tgt = patch_targets(nxt.reshape(-1, 3, s.frame, s.frame), s, region)
        cp = patch_targets(cur.reshape(-1, 3, s.frame, s.frame), s, region)
        err = (pred - tgt).pow(2).mean(-1)
        copy_err = (cp - tgt).pow(2).mean(-1)
        if weight_from == "uniform":
            total = total + err.mean()
        else:
            if weight_from == "input":
                pv = patch_targets(prev.reshape(-1, 3, s.frame, s.frame), s, region)
                change = (cp - pv).pow(2).mean(-1)
            else:
                change = copy_err
            w = change / (change.mean() + 1e-8) + floor
            total = total + (w * err).sum() / w.sum()
        w_stat = copy_err / (copy_err.mean() + 1e-8) + 0.1
        stats[f"col{i}_vs_copy"] = float(err.mean().detach() / (copy_err.mean() + 1e-8))
        stats[f"col{i}_w_vs_copy"] = float((w_stat * err).sum().detach() / ((w_stat * copy_err).sum() + 1e-8))
    return total / len(cols) + wake_loss(enc.energy), stats
