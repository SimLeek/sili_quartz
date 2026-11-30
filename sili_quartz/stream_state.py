"""Start a training window from the actor's streaming state, not from zero.

The streaming actor carries Qwen3.5's state across every decision: the
Gated DeltaNet layers' recurrent and conv states, and the full-attention
layers' KV window (sink + recent turns). `snapshot` copies that state;
`frozen_cache` turns a snapshot into a read-only cache for a training
forward: each layer returns the saved state joined with the window's new
tokens and never writes back. So the forward and the gradient-checkpoint
replay read the same state, and the window's gradient reaches how the
state is read (and stored, within the window); the saved state itself is a
constant.
"""

from __future__ import annotations

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer, LinearAttentionLayer


def snapshot(cache, layer_types: list[str]) -> list[dict]:
    """Detached copies of a streaming cache's per-layer state (same device)."""
    out = []
    for i, kind in enumerate(layer_types):
        layer = cache.layers[i]
        if kind == "linear_attention":
            out.append({"conv": layer.conv_states[0].detach().clone(), "rec": layer.recurrent_states[0].detach().clone()})
        else:
            out.append({"k": layer.keys.detach().clone(), "v": layer.values.detach().clone()})
    return out


class _FrozenLinear(LinearAttentionLayer):
    def __init__(self, conv: torch.Tensor, rec: torch.Tensor):
        super().__init__()
        self.conv_states[0], self.recurrent_states[0] = conv, rec
        self.is_conv_states_initialized[0] = self.is_recurrent_states_initialized[0] = True
        self.has_previous_state[0] = True
        self.conv_kernel_size[0] = conv.shape[-1]
        self.dtype, self.device = conv.dtype, conv.device

    def update_conv_state(self, conv_states, state_idx: int = 0, **kwargs):
        return torch.cat([self.conv_states[state_idx].to(conv_states.dtype), conv_states], dim=-1)

    def update_recurrent_state(self, recurrent_states, state_idx: int = 0, **kwargs):
        return recurrent_states


class _FrozenKV(DynamicLayer):
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        super().__init__()
        self.keys, self.values = k, v
        self.dtype, self.device = k.dtype, k.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        return (torch.cat([self.keys.to(key_states.dtype), key_states], dim=-2),
                torch.cat([self.values.to(value_states.dtype), value_states], dim=-2))


def frozen_cache(snap: list[dict], config, device=None, dtype=None) -> DynamicCache:
    """A read-only cache holding a snapshot. Use with `allow_checkpointed_cache`."""
    cache = DynamicCache(config=config)
    layers = []
    for s in snap:
        mv = (lambda x: x.to(device=device, dtype=dtype if dtype is not None and x.is_floating_point() else x.dtype))
        if "rec" in s:
            # the recurrent state stays float32 (the chunked delta rule accumulates in it)
            layers.append(_FrozenLinear(mv(s["conv"]), s["rec"].to(device=device, dtype=torch.float32)))
        else:
            layers.append(_FrozenKV(mv(s["k"]), mv(s["v"])))
    cache.layers = layers
    return cache


def allow_checkpointed_cache(model, on: bool = True) -> None:
    """Let gradient-checkpointed decoder layers keep a passed cache (they drop
    it by default, since a writing cache would be updated twice on replay; a
    frozen cache never writes)."""
    for m in model.modules():
        if hasattr(type(m), "_can_checkpoint_with_cache"):
            m._can_checkpoint_with_cache = on
