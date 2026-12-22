"""A small Qwen3.5-style hybrid decoder (Gated DeltaNet layers + gated full attention), zero- or random-init,
run over segments with its recurrent state carried from one segment to the next.

The layers are transformers' own (`Qwen3_5TextModel`'s decoder layers, attention through sdpa, causal). Each
forward covers one segment of the stream from its start: the Gated DeltaNet layers start from the state the
previous segment ended with (`Carry`: their short-convolution window and recurrent matrix, detached), the
full-attention layers see the segment only (no KV kept across segments). Acting re-runs the segment so far at
each decision and training runs the whole segment, so both compute the same function of the same inputs.

`Carry` stands in for transformers' cache: it serves the calls the layers make (has_previous_state,
update_conv_state, update_recurrent_state, update), stores new states instead of writing them in place (so a
graph through them stays valid), and returns attention's keys and values unchanged (no KV across calls).
"""

from __future__ import annotations

import contextlib

import torch
from torch import Tensor, nn

_GDN_FUNCS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")


@contextlib.contextmanager
def torch_gated_delta(on: bool):
    """on: the Gated DeltaNet rule through transformers' plain-torch reference instead of the package kernel
    (flash-linear-attention, Triton) transformers picked at import, e.g. on the CPU, where Triton cannot run."""
    if not on:
        yield
        return
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    saved = {n: getattr(M, n) for n in _GDN_FUNCS}
    try:
        for n, f in saved.items():
            setattr(M, n, getattr(f, "__wrapped__", f))
        yield
    finally:
        for n, f in saved.items():
            setattr(M, n, f)


class _LayerView:
    """What a Gated DeltaNet layer reads from cache_params.layers[i]."""

    record_past = True  # never the fused single-token path, which updates the conv state in place

    def __init__(self, carry: "Carry", i: int):
        self.carry, self.i = carry, i

    @property
    def conv_states(self):
        return [self.carry.conv_in[self.i]]

    @property
    def recurrent_states(self):
        return [self.carry.rec_in[self.i]]


class Carry:
    """Gated DeltaNet states in (from the last segment, or None) and out (after this forward)."""

    def __init__(self, n_layers: int, conv: list | None = None, rec: list | None = None):
        self.n = n_layers
        self.conv_in = list(conv) if conv is not None else [None] * n_layers
        self.rec_in = list(rec) if rec is not None else [None] * n_layers
        self.conv_out = list(self.conv_in)
        self.rec_out = list(self.rec_in)
        self.layers = [_LayerView(self, i) for i in range(n_layers)]

    def has_previous_state(self, layer_idx: int, state_idx: int = 0) -> bool:
        return self.rec_in[layer_idx] is not None

    def update_conv_state(self, conv_states: Tensor, layer_idx: int, conv_kernel_size: int | None = None,
                          **_kw) -> Tensor:
        prev = self.conv_in[layer_idx]
        full = conv_states if prev is None else torch.cat([prev, conv_states], -1)
        self.conv_out[layer_idx] = full[..., -conv_kernel_size:] if conv_kernel_size else full
        return full

    def update_recurrent_state(self, recurrent_states: Tensor, layer_idx: int, **_kw) -> Tensor:
        self.rec_out[layer_idx] = recurrent_states
        return recurrent_states

    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int, *_a, **_kw):
        return key_states, value_states  # attention: this forward's tokens only

    def next(self) -> "Carry":
        """The carry for the next segment: this forward's final states, detached."""
        det = lambda xs: [None if x is None else x.detach() for x in xs]  # noqa: E731
        return Carry(self.n, det(self.conv_out), det(self.rec_out))

    def select(self, rows: Tensor) -> "Carry":
        pick = lambda xs: [None if x is None else x[rows] for x in xs]  # noqa: E731
        return Carry(self.n, pick(self.conv_in), pick(self.rec_in))


def hybrid_config(width: int = 256, layers: int = 4, heads: int = 4, kv_heads: int = 2, mlp: int = 768,
                  full_every: int = 4):
    """Qwen3.5's layout at a small size: every full_every-th layer full attention, the rest Gated DeltaNet."""
    from transformers import Qwen3_5TextConfig

    head_dim = width // heads
    types = ["full_attention" if (i + 1) % full_every == 0 else "linear_attention" for i in range(layers)]
    cfg = Qwen3_5TextConfig(vocab_size=8, hidden_size=width, intermediate_size=mlp, num_hidden_layers=layers,
                            num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
                            linear_num_key_heads=heads, linear_num_value_heads=heads,
                            linear_key_head_dim=head_dim // 2, linear_value_head_dim=head_dim // 2,
                            layer_types=types, max_position_embeddings=1 << 16)
    cfg._attn_implementation = "sdpa"  # causal without a mask (eager would attend to the future)
    return cfg


class HybridDecoder(nn.Module):
    """forward(x (B, L, width), carry) -> (hidden (B, L, width), per-layer outputs, carry after)."""

    def __init__(self, cfg, init: str, seed: int = 0):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

        from sili_quartz.vision.column_encoder import lecun_init_, zero_init_

        assert init in ("random", "zero"), init
        torch.manual_seed(seed)
        self.cfg = cfg
        tm = Qwen3_5TextModel(cfg)
        self.layers, self.norm, self.rotary = tm.layers, tm.norm, tm.rotary_emb
        del tm
        if init == "zero":
            zero_init_(self)
        else:
            lecun_init_(self)
        # zero_init_ / lecun_init_ touch Linear, Conv and norms only: A_log and dt_bias keep Qwen3.5's values

    def forward(self, x: Tensor, carry: Carry | None = None) -> tuple[Tensor, list[Tensor], Carry]:
        b, l, _ = x.shape
        c = Carry(len(self.layers)) if carry is None else Carry(len(self.layers), carry.conv_in, carry.rec_in)
        pos = torch.arange(l, device=x.device)[None].expand(b, l)
        pe = self.rotary(x, pos[None].expand(3, b, l))  # Qwen3.5's 3-axis (mrope) positions, all on one axis
        outs = []
        with torch_gated_delta(x.device.type == "cpu"):
            for layer in self.layers:
                x = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos, past_key_values=c)
                outs.append(x)
        return self.norm(x), outs, c
