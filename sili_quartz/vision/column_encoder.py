"""A small Qwen3.5 vision tower, zero- or LeCun-init, trained by column-average next-input prediction.

The encoder is transformers' `Qwen3_5VisionModel` (a ViT: one patch convolution over `temporal` frames,
`depth` blocks, then a 2 x 2 merger), at a small width. Nothing pretrained.

Columns (sili_quartz/columns.py, bend_proofs/column_input_prediction): the layers are cut into chunks of
`chunk` blocks; at every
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
density at DENSITY_RANGE's ceiling; dose 0.33. The wake gradient (a forced-fired entry gets wake x a random sign)
is per token (wake_per_token) with a fresh sign at every fire (wake_resample), as in every run of the results doc:
a fixed sign per neuron pushes it the same way at every fire, which Adam turns into a steady drift. local_wake:
the wake trains only the fired neuron's own fc1 weights and bias (ScanEnergy.wake_local), not every earlier
layer.

Zero init: every Linear / Conv weight and bias and the position embedding at 0, norm weights 1. Then every
activation is 0 and only energy's forced firing breaks the symmetry. Random init: LeCun normal (std
1 / sqrt(fan_in)) on every Linear / Conv, biases 0, so pre-activations sit near unit variance, the operating
point the activation mean assumes (transformers' std 0.02 left activity far below it: energy read every
neuron as too quiet and forced it). stagger: each neuron's energy starts uniform in [0, 2) instead of 0, so a
zero-init layer does not charge and fire all at once.
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sili_quartz.columns import DepthColumns, column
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

    init = {"random": "lecun"}.get(init, init)  # checkpoints saved before the rename
    assert init in ("lecun", "zero"), init
    torch.manual_seed(seed)
    model = Qwen3_5VisionModel._from_config(vision_config(spec), attn_implementation="sdpa")
    if init == "zero":
        zero_init_(model)
    else:
        lecun_init_(model)
    return model.float()


# --- attention: one call for all images (older GPUs) --------------------------------------------------------


def _one_call_attention_forward(self, hidden_states: Tensor, cu_seqlens: Tensor,
                                position_embeddings: tuple[Tensor, Tensor] | None = None, max_seqlen=None,
                                **kwargs) -> Tensor:
    """Qwen3_5VisionAttention.forward for images that all have `self.tokens_per_image` tokens: the same
    qkv, rotary embedding, sdpa and proj, with every image's attention in one sdpa call over (images, heads,
    tokens, head_dim) instead of one call per image. cu_seqlens is not read (no GPU -> CPU sync)."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision

    n, t = hidden_states.shape[0], self.tokens_per_image
    q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    q, k, v = (x.reshape(n // t, t, self.num_heads, -1).transpose(1, 2) for x in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, scale=self.scaling)  # (images, heads, t, head_dim)
    return self.proj(out.transpose(1, 2).reshape(n, -1))


def one_call_attention_(model: nn.Module, tokens_per_image: int) -> None:
    """For GPUs without flash attention (compute capability below 8.0, e.g. the P40). There, transformers'
    vision attention runs sdpa once per image (it only batches variable-length images through flash
    attention), and reads the image lengths back to the CPU in every block: 480 small attention calls a
    step at batch 16 x 5 windows x 6 blocks. Every image here has the same tokens, so one call computes the
    same attention (tests/test_column_encoder.py checks it). Replaces each block's attention forward in place;
    weights and state_dict keys are unchanged. Where flash attention is available, keep transformers'
    version (attention "per_image", with attn_implementation flash attention)."""
    for blk in model.blocks:
        blk.attn.tokens_per_image = tokens_per_image
        blk.attn.forward = types.MethodType(_one_call_attention_forward, blk.attn)


def _linear_patch_embed_forward(self, hidden_states: Tensor) -> Tensor:
    """Qwen3_5VisionPatchEmbed.forward as a linear layer: the Conv3d's kernel equals its stride, so each token
    (channels, frames, y, x flattened, the conv weight's order) is one dot product per output: the same weights."""
    w = self.proj.weight
    return F.linear(hidden_states.to(w.dtype).reshape(-1, w[0].numel()), w.reshape(w.shape[0], -1), self.proj.bias)


def linear_patch_embed_(model: nn.Module) -> None:
    """For older GPUs (e.g. the P40): cuDNN's weight gradient for the patch embedding's Conv3d (kernel =
    stride) took 10.6 ms a step at batch 16, 20% of the GPU time; as a linear layer it is an ordinary matrix
    multiply. Replaces the forward in place; weights and state_dict keys are unchanged. Elsewhere keep
    transformers' version (patch_embed "conv")."""
    model.patch_embed.forward = types.MethodType(_linear_patch_embed_forward, model.patch_embed)


# --- tokens -------------------------------------------------------------------------------------------------


def patchify(frames: Tensor, spec: EncoderSpec) -> Tensor:
    """frames (N, temporal, 3, H, W) in [-1, 1] (or [0, 1]) -> tokens (N * grid^2, 3 * temporal * patch^2), in the Qwen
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




def tokens_to_image(values: Tensor, spec: EncoderSpec, region: int) -> Tensor:
    """patch_targets' inverse: per token values (N * tokens, 3 * out_px^2) -> (N, 3, H / k, W / k), k = region /
    out_px (e.g. a column's prediction as a pooled image)."""
    q, g = spec.out_px, spec.frame // region
    if region == spec.patch:
        m = spec.merge
        x = values.reshape(-1, g // m, g // m, m, m, 3, q, q).permute(0, 5, 1, 3, 6, 2, 4, 7)
    else:
        x = values.reshape(-1, g, g, 3, q, q).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(-1, 3, g * q, g * q)


# --- energy per spatial position across frames ----------------------------------------------------------


class _PositionRows(nn.Module):
    """Wraps an activation: its output (B * L * P, n), tokens in (clip, frame, position) order, is shown to the
    energy site as (B * P, L, n), one row per (clip, position) stepped over the L frames, then put back."""

    def __init__(self, act: nn.Module, per_frame: int):
        super().__init__()
        self.act, self.site, self.per_frame = act, nn.Identity(), per_frame
        self.shape: tuple[int, int] | None = None  # (B, L), set before each forward
        # energy_target: the ScanSite, and before each forward the input per token (B * L * P, values); each
        # neuron of a value's group is to carry that value (the site's entry_mean)
        self.scan_site: ScanSite | None = None
        self.target: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        y = self.act(x)
        assert self.shape is not None, "set the (clips, frames) shape before the forward"
        b, l = self.shape
        n = y.shape[-1]
        if self.target is not None:
            v = self.target.shape[-1]
            tgt = self.target.repeat_interleave(n // v, -1)  # neuron j carries value j // group (DepthColumns)
            tgt = tgt.reshape(b, l, self.per_frame, n).transpose(1, 2).reshape(b * self.per_frame, l, n)
            # over the site mean, floored as the self-set setpoints are (a black pixel still asks a little)
            self.scan_site.entry_mean = (tgt / self.scan_site.mean).clamp(min=0.1)
        z = self.site(y.reshape(b, l, self.per_frame, n).transpose(1, 2).reshape(b * self.per_frame, l, n))
        return z.reshape(b, self.per_frame, l, n).transpose(1, 2).reshape(-1, n)


def activation_mean_gelu_tanh() -> float:
    """E|gelu_tanh(z)|, z ~ N(0, 1): the layer's mean activity at a unit-variance operating point (no
    reference network)."""
    z = torch.linspace(-12, 12, 200_001, dtype=torch.float64)
    w = torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    g = F.gelu(z, approximate="tanh")
    return float((g.abs() * w).sum() * (z[1] - z[0]))


def attach_energy(model: nn.Module, spec: EncoderSpec, dose: float = 0.33, rate_tau: float = 1e3,
                  local_wake: bool = False, wake_resample: bool = True, wake_per_token: bool = True,
                  target: str = "none") -> ScanEnergy:
    """ScanEnergy on every block's MLP activation and on the merger's, per spatial position across frames.
    local_wake: the wake gradient trains only the linear layer before each activation (ScanEnergy.wake_local;
    the trainer adds energy.local_wake_grads to its gradients). target (block MLP sites; the merger keeps
    the usual energy): "none" each neuron's setpoint is its own long-run rate (self-set); "copy" each
    neuron is driven to carry its value's current input (entry_mean; for MLP columns, whose mean is then
    copy, so energy and copy agree); "predict" the same drive, but each activity is paid for when the next
    frame's input arrives (ScanSite.predictive): energy balances when a neuron predicted the next input."""
    assert target in ("none", "copy", "predict"), target
    mean = activation_mean_gelu_tanh()
    mlps = [blk.mlp for blk in model.blocks] + [model.merger]
    per_frame = [spec.grid ** 2] * len(model.blocks) + [(spec.grid // spec.merge) ** 2]
    wrappers, sites = [], []
    for k, (mlp, pf) in enumerate(zip(mlps, per_frame)):
        mlp.act_fn = _PositionRows(mlp.act_fn, pf)
        wrappers.append(mlp.act_fn)
        local = [mlp.linear_fc1.weight, mlp.linear_fc1.bias] if local_wake else None
        sites.append(ScanSite(mlp.act_fn.site, mean=mean, density=DENSITY_RANGE[1], local=local))
        if target != "none" and k < len(model.blocks):
            mlp.act_fn.scan_site = sites[-1]
            sites[-1].predictive = target == "predict"
    energy = ScanEnergy(sites)
    for s in sites:
        s.drive_mult = energy.decay_div / (energy.decay_div - 1)
        targeted = any(w.scan_site is s for w in wrappers)
        s.rate_tau = None if targeted else rate_tau  # a targeted site's setpoint is its input, entry by entry
        s.rate_floor, s.rate_ceiling, s.rate_source = 0.1, 10.0, "mixed"
    energy.set_dose(cost_scale=dose, noise_scale=dose)
    energy.wake_resample, energy.wake_per_token, energy.wake_local = wake_resample, wake_per_token, local_wake
    energy.wrappers = wrappers
    return energy


def set_energy_shape(energy: ScanEnergy | None, clips: int, frames: int) -> None:
    if energy is not None:
        for w in energy.wrappers:
            w.shape = (clips, frames)


def clear_energy_logs(energy: ScanEnergy | None) -> None:
    """Drop the per-step lists (setpoint error, KL, setpoint shares, injections, pending local wake) without
    begin_step, which would also fix the noise seed and snapshot states for recompute: call once per step."""
    if energy is not None:
        energy.aux_terms, energy.kl_terms, energy.share_stats, energy.injections = [], [], {}, []
        energy.wake_pending = []


# --- forward with columns ---------------------------------------------------------------------------------


class ColumnEncoder(nn.Module):
    """The vision tower and its column readouts. forward(frames) -> (merged tokens, [column predictions])."""

    def __init__(self, spec: EncoderSpec, init: str, seed: int = 0, energy: bool = True, dose: float = 0.33,
                 stagger: bool = False, local_wake: bool = False, wake_resample: bool = True,
                 wake_per_token: bool = True, input_member: bool = True, input_skip: bool = False,
                 attention: str = "per_image", patch_embed: str = "conv", column_from: str = "blocks",
                 energy_target: str = "none"):
        """column_from: what the block columns average. "blocks" (default) each block's output, the residual
        stream (signed, dense: never off); "mlp" each block's MLP hidden units after the GELU (and after energy,
        what fc2 reads): mostly positive like firing rates, spec.mlp / values neurons per value. The merger
        column reads the merged tokens either way. energy_target (pixels in [0, 1]): what energy drives each
        block MLP neuron toward, attach_energy's target, by value group (neuron j carries value j // (mlp /
        values)). With column_from "mlp" those are the column's own neurons; with "blocks" the columns read
        the residual stream and the targeted MLP neurons only feed it. attention: "per_image" transformers' vision attention (the normal version); "one_call" one sdpa
        call for every image, for GPUs without flash attention (one_call_attention_). patch_embed: "conv"
        transformers' Conv3d (the normal version); "linear" the same weights as a linear layer, for older GPUs
        (linear_patch_embed_)."""
        super().__init__()
        self.spec, self.init, self.stagger, self._staggered = spec, init, stagger, False
        assert not (input_member and input_skip), "one way to add the input: input_skip needs input_member False"
        self.input_member, self.input_skip = input_member, input_skip
        self.model = build_encoder(spec, init, seed)
        assert attention in ("per_image", "one_call"), attention
        self.attention = attention
        if attention == "one_call":
            one_call_attention_(self.model, spec.grid ** 2)
        assert patch_embed in ("conv", "linear"), patch_embed
        self.patch_embed = patch_embed
        if patch_embed == "linear":
            linear_patch_embed_(self.model)
        assert energy_target == "none" or energy, "energy_target needs energy"
        self.energy_target = energy_target
        self.energy = (attach_energy(self.model, spec, dose, local_wake=local_wake, wake_resample=wake_resample,
                                     wake_per_token=wake_per_token, target=energy_target) if energy else None)
        assert column_from in ("blocks", "mlp"), column_from
        self.column_from = column_from
        if column_from == "blocks":
            self.columns = DepthColumns(self.model.blocks, spec.chunk, spec.group)
        else:
            assert spec.mlp % spec.values == 0 and spec.mlp // spec.values >= 2, (spec.mlp, spec.values)
            self.columns = DepthColumns([blk.mlp.act_fn for blk in self.model.blocks], spec.chunk,
                                        spec.mlp // spec.values)
        # keep_neurons: each forward also keeps its columns before the average over each value's group,
        # detached, in self.neurons ((tokens, values, group) per column; e.g. to show single neurons)
        self.keep_neurons, self.neurons = False, None
        # the region each column predicts: one patch per block column, the merger's 2 x 2 patches
        self.regions = [spec.patch] * (spec.depth // spec.chunk) + [spec.patch * spec.merge]

    def _stagger_once(self) -> None:
        """stagger: energy states uniform in [0, 2) (they exist after the first call)."""
        if self.stagger and self.energy is not None and not self._staggered:
            g = torch.Generator(device="cpu").manual_seed(4242)
            for st in self.energy.states:
                st.copy_(torch.rand(st.shape, generator=g) * 2.0)
            self._staggered = True

    def forward(self, clips: Tensor) -> tuple[Tensor, list[Tensor]]:
        """clips (B, L, 3, H, W) in [-1, 1] (or [0, 1]). Each of the L - temporal + 1 windows of `temporal` frames is one
        image (grid (1, g, g)). Returns the merged tokens (B * windows * (g / m)^2, out) and per column
        (chunks, then the merger) its predicted values (tokens, values)."""
        s = self.spec
        b, l = clips.shape[:2]
        windows = l - s.temporal + 1
        stacked = torch.stack([clips[:, i:i + s.temporal] for i in range(windows)], 1)
        stacked = stacked.reshape(b * windows, s.temporal, 3, s.frame, s.frame)
        grid = torch.tensor([[1, s.grid, s.grid]] * (b * windows), device=clips.device)
        set_energy_shape(self.energy, b, windows)
        cur = stacked[:, -1]  # each window's last frame: the input, and copy's prediction
        inp, inp_merge = patch_targets(cur, s, s.patch), patch_targets(cur, s, s.patch * s.merge)
        if self.energy_target != "none":
            for w in self.energy.wrappers:
                if w.scan_site is not None:
                    w.target = inp
        merged = self.model(patchify(stacked, s), grid_thw=grid).pooler_output
        self._stagger_once()
        # input_member: the input is one more member of every column's average, on each of a value's neurons
        # (a column whose blocks output 0 predicts copy / (chunk + 1), the merger's copy / 2)
        mem, mem_merge = ([inp], [inp_merge]) if self.input_member else ((), ())
        per = self.keep_neurons
        cols = self.columns(mem, per_neuron=per) + [column([merged], s.out // s.values, mem_merge, per_neuron=per)]
        if per:
            self.neurons = [c.detach() for c in cols]
            cols = [c.mean(-1) for c in cols]
        if self.input_skip:
            # the input added to every column's average: a silent column predicts copy exactly, so the
            # blocks only carry the change
            cols = [c + inp for c in cols[:-1]] + [cols[-1] + inp_merge]
        return merged, cols


def column_loss(enc: ColumnEncoder, clips: Tensor, floor: float = 0.1, weight_from: str = "uniform",
                keep: list | None = None) -> tuple[Tensor, dict]:
    """Next-frame prediction from every window but the last: window ending at frame t predicts frame t + 1.
    Squared error per token. weight_from "uniform" (default): every token weighs the same (floor unused).
    Otherwise weighted by the token's change over its mean + floor (see the module docstring for what each
    did to readout and prediction). weight_from "target":
    the change t -> t + 1 (copy's error), which reads the target and biases the optimum toward change
    (bend_proofs/column_input_prediction laws 12-14); "input": the change t - 1 -> t, known before the
    target (law 15: unbiased). Returns (loss, stats): per column the unweighted prediction error over
    copy's (below 1 = better than copy) and the error weighted by the target's change (floor 0.1 in stats
    whatever the training weight, so runs stay comparable). keep: a list that gets each column's
    predictions, detached, (B, windows - 1, tokens per window, values) (e.g. to show them)."""
    assert weight_from in ("uniform", "target", "input")
    s = enc.spec
    b, l = clips.shape[:2]
    windows = l - s.temporal + 1
    _, cols = enc(clips)
    nxt = clips[:, s.temporal:]            # frames t + 1 for windows 0 .. windows - 2
    cur = clips[:, s.temporal - 1:l - 1]   # frames t (copy)
    prev = clips[:, s.temporal - 2:l - 2]  # frames t - 1 (the window's first frame; temporal >= 2)
    n_used = windows - 1
    total, stats = 0.0, {}
    for i, (col, region) in enumerate(zip(cols, enc.regions)):
        per_win = col.shape[0] // (b * windows)
        pred = col.reshape(b, windows, per_win, -1)[:, :n_used]
        if keep is not None:
            keep.append(pred.detach())
        pred = pred.reshape(-1, s.values)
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
    return total / len(cols), stats
