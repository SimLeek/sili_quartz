"""A small Qwen3.5-style hybrid decoder (Gated DeltaNet layers + gated full attention), zero- or LeCun-init,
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
import weakref

import torch
from torch import Tensor, nn

_GDN_FUNCS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
_RUNNING: list = []  # (Gated DeltaNet module, this call's token count) while its layer runs


def _conv_with_site(conv):
    """causal_conv1d_fn, then the running layer's `conv_site` (q, k, v after the conv's SiLU) on this call's
    tokens (the carried prefix the layer drops afterwards is left as is). (B, C, L) in and out."""
    def f(x, *a, **kw):
        out = conv(x, *a, **kw)
        if not _RUNNING:
            return out
        mod, n = _RUNNING[-1]
        tail = mod.conv_site(out[..., -n:].transpose(1, 2)).transpose(1, 2)
        return torch.cat([out[..., :-n], tail], -1) if out.shape[-1] > n else tail
    return f


@contextlib.contextmanager
def torch_gated_delta(on: bool):
    """on: the Gated DeltaNet rule through transformers' plain-torch reference instead of the package kernel
    (flash-linear-attention, Triton) transformers picked at import, e.g. on the CPU, where Triton cannot run.
    Always: the short convolution's output passes through the layer's `conv_site` (an energy site)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    names = (_GDN_FUNCS if on else ()) + ("causal_conv1d_fn",)
    saved = {n: getattr(M, n) for n in names}
    try:
        for n in _GDN_FUNCS if on else ():
            setattr(M, n, getattr(saved[n], "__wrapped__", saved[n]))
        M.causal_conv1d_fn = _conv_with_site(saved["causal_conv1d_fn"])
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

    def __init__(self, n_layers: int, conv: list | None = None, rec: list | None = None, kv: dict | None = None,
                 pos0: int = 0):
        """kv: attention keys and values kept across calls (acting step by step over a long window; None: each
        call sees its own tokens only). pos0: tokens already fed (the rotary positions continue from there)."""
        self.n = n_layers
        self.kv, self.pos0, self.n_tokens = kv, pos0, 0
        self.conv_in = list(conv) if conv is not None else [None] * n_layers
        self.rec_in = list(rec) if rec is not None else [None] * n_layers
        self.conv_out = list(self.conv_in)
        self.rec_out = list(self.rec_in)
        # weak: a cycle (Carry -> view -> Carry) would keep every forward's graph alive until a full gc pass
        self.layers = [_LayerView(weakref.proxy(self), i) for i in range(n_layers)]

    def has_previous_state(self, layer_idx: int, state_idx: int = 0) -> bool:
        return self.rec_in[layer_idx] is not None

    def update_conv_state(self, conv_states: Tensor, layer_idx: int, conv_kernel_size: int | None = None,
                          **_kw) -> Tensor:
        prev = self.conv_in[layer_idx]
        full = conv_states if prev is None else torch.cat([prev, conv_states], -1)
        self.conv_out[layer_idx] = full[..., -conv_kernel_size:].clone() if conv_kernel_size else full  # not a view of all of full
        return full

    def update_recurrent_state(self, recurrent_states: Tensor, layer_idx: int, **_kw) -> Tensor:
        self.rec_out[layer_idx] = recurrent_states
        return recurrent_states

    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int, *_a, **_kw):
        if self.kv is None:
            return key_states, value_states  # attention: this forward's tokens only
        prev = self.kv.get(layer_idx)
        if prev is not None:
            key_states = torch.cat([prev[0], key_states], -2)
            value_states = torch.cat([prev[1], value_states], -2)
        self.kv[layer_idx] = (key_states, value_states)
        return key_states, value_states

    def next(self) -> "Carry":
        """The carry for the next segment: this forward's final states, detached."""
        det = lambda xs: [None if x is None else x.detach() for x in xs]  # noqa: E731
        return Carry(self.n, det(self.conv_out), det(self.rec_out))

    def cont(self) -> "Carry":
        """next(), keeping the attention cache and positions: the next call continues this one's window."""
        c = self.next()
        c.kv = None if self.kv is None else {i: (k.detach(), v.detach()) for i, (k, v) in self.kv.items()}
        c.pos0 = self.pos0 + self.n_tokens
        return c

    def select(self, rows: Tensor) -> "Carry":
        pick = lambda xs: [None if x is None else x[rows] for x in xs]  # noqa: E731
        kv = None if self.kv is None else {i: (k[rows], v[rows]) for i, (k, v) in self.kv.items()}
        return Carry(self.n, pick(self.conv_in), pick(self.rec_in), kv, self.pos0)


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

        init = {"random": "lecun"}.get(init, init)  # checkpoints saved before the rename
        assert init in ("lecun", "zero"), init
        torch.manual_seed(seed)
        self.cfg = cfg
        tm = Qwen3_5TextModel(cfg)
        self.layers, self.norm, self.rotary = tm.layers, tm.norm, tm.rotary_emb
        del tm
        if init == "zero":
            zero_init_(self)
            for m in self.modules():  # Qwen3.5's residual RMSNorm scales by 1 + weight: 0 is its identity
                if type(m).__name__ == "Qwen3_5RMSNorm":
                    m.weight.data.zero_()
        else:
            lecun_init_(self)
        # zero_init_ / lecun_init_ touch Linear, Conv and norms only: A_log and dt_bias keep Qwen3.5's values
        self._add_sites()

    def _add_sites(self) -> None:
        """Identity modules where energy sites go that are not a module's output already: the gated MLP's
        product (down_proj's input), the Gated DeltaNet's q, k, v after the conv's SiLU and its gated norm's
        output (out_proj's input)."""
        def through(site):
            return lambda _m, args: (site(args[0]), *args[1:])

        for layer in self.layers:
            layer.mlp.product = nn.Identity()
            layer.mlp.down_proj.register_forward_pre_hook(through(layer.mlp.product))
            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn
                la.conv_site, la.out_in = nn.Identity(), nn.Identity()
                la.out_proj.register_forward_pre_hook(through(la.out_in))

    def energy_sites(self) -> list[tuple[nn.Module, str, int]]:
        """(module, kind, layer) for every input of a weight that starts at 0 under zero init: the residual
        reads (both norms), the gated MLP (SiLU and product), the Gated DeltaNet (the conv's input, z, q, k, v after
        the conv, out_proj's input),
        full attention's k and v, and the final norm (the heads' input). Forced firing at each gives every weight a
        nonzero input; with the SiLU alone a zero-init gated MLP stays at 0 (down(silu(g) * up), up = down = 0)."""
        out = []
        for i, layer in enumerate(self.layers):
            out.append((layer.input_layernorm, "norm", i))
            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn  # in_proj_qkv feeds the conv, in_proj_z the output gate silu(z)
                out += [(la.in_proj_qkv, "linear", i), (la.in_proj_z, "linear", i), (la.conv_site, "silu", i),
                        (la.out_in, "gated", i)]
            else:
                # k: q and k each get a gradient only through the other (q . k), so one of them is a site
                out += [(layer.self_attn.k_proj, "linear", i), (layer.self_attn.v_proj, "linear", i)]
            out += [(layer.post_attention_layernorm, "norm", i), (layer.mlp.act_fn, "silu", i),
                    (layer.mlp.product, "gated", i)]
        out.append((self.norm, "norm", len(self.layers) - 1))
        return out

    def forward(self, x: Tensor, carry: Carry | None = None) -> tuple[Tensor, list[Tensor], Carry]:
        b, l, _ = x.shape
        c = Carry(len(self.layers)) if carry is None else Carry(len(self.layers), carry.conv_in, carry.rec_in,
                                                                carry.kv, carry.pos0)
        c.n_tokens = l
        pos = torch.arange(c.pos0, c.pos0 + l, device=x.device)[None].expand(b, l)
        pe = self.rotary(x, pos[None].expand(3, b, l))  # Qwen3.5's 3-axis (mrope) positions, all on one axis
        outs = []
        with torch_gated_delta(x.device.type == "cpu"):
            for layer in self.layers:
                gdn = hasattr(layer, "linear_attn")
                if gdn:
                    _RUNNING.append((layer.linear_attn, l))
                try:
                    x = layer(x, position_embeddings=pe, attention_mask=None, position_ids=pos, past_key_values=c)
                finally:
                    if gdn:
                        _RUNNING.pop()
                outs.append(x)
        return self.norm(x), outs, c
