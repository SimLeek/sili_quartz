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


MARKER = "\x00CONTENT\x00"


def turn_text(processor, system: str, user_text: str, prefill: str) -> str:
    """The text the streaming actor feeds per turn after the previous action's
    owed tail: end of turn, the user turn with its image, the assistant prefill."""
    from PIL import Image

    dummy = Image.new("RGB", (64, 64))
    user = {"role": "user", "content": [{"type": "text", "text": user_text}, {"type": "image", "image": dummy}]}
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, user,
            {"role": "assistant", "content": [{"type": "text", "text": MARKER}]}, user,
            {"role": "assistant", "content": [{"type": "text", "text": prefill}]}]
    two = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, continue_final_message=True)
    return two.split(MARKER, 1)[1]


def owed_after(row: dict, tok, action_end: str = "<|action_end|>") -> str:
    """What the actor fed of a decision's action at the start of the next turn
    (its last sampled token and the end tag), as StreamingPolicy computes it."""
    sampled, raw = row.get("sampled") or [], row.get("raw") or ""
    held = tok.decode(sampled[:-1], skip_special_tokens=False)
    return raw[len(held):] if raw.startswith(held) else action_end


def stream_window(model, processor, snap: dict, rows: list[dict], frames: list, ttext: str,
                  think_ids: dict | None = None) -> tuple[dict, list[dict], "torch.Tensor"]:
    """The token stream the actor fed for `rows` (the decisions right after the
    snapshot), as one forward's inputs continuing from the snapshot.

    Returns (inputs incl. position_ids and the frozen cache, turns, targets):
    turn k has 'state' (its user turn's last token), 'action' (positions whose
    previous position predicts each sampled action token; the last one is the
    next turn's first position, as the actor never feeds its last sampled
    token) and 'think' (positions of the thought tokens). targets = input ids
    with each turn's last sampled token at its 'action' end, so log-probs are
    of what was sampled. think_ids: {"open": [...], "close": [...], "after_end":
    [...], "end": id} to rebuild thoughts."""
    tok = processor.tokenizer
    dev = model.device
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    owed, pos0 = snap["owed"], snap["next_pos"]
    ids, pv, grids, mm, positions, turns, overrides, starts = [], [], [], [], [], [], [], []
    for k, (r, frame) in enumerate(zip(rows, frames)):
        enc = processor(text=[owed + ttext], images=[frame], return_tensors="pt")
        prompt = enc["input_ids"][0].tolist()
        fed, think = [], []
        if r.get("thought") and think_ids:
            th = list(r["thought"])
            start = len(prompt) + len(think_ids["open"])
            think = list(range(start, start + len(th)))
            fed += think_ids["open"] + th + (think_ids["after_end"] if th[-1] == think_ids["end"] else think_ids["close"])
        sampled = list(r.get("sampled") or [])
        last = k == len(rows) - 1
        fed += sampled if last else sampled[:-1]  # the window's last turn: feed all, so every target is in range
        chunk = prompt + fed
        mt = torch.cat([enc["mm_token_type_ids"][0], torch.zeros(len(fed), dtype=enc["mm_token_type_ids"].dtype)])
        rel, _ = model.model.get_rope_index(torch.tensor([chunk], device=dev), mm_token_type_ids=mt[None].to(dev),
                                            image_grid_thw=enc["image_grid_thw"].to(dev))
        base = len(ids)
        starts.append(base)
        a0 = base + len(prompt) + (len(fed) - (len(sampled) if last else max(len(sampled) - 1, 0)))
        state = base + max(j for j, t in enumerate(prompt) if t == im_end)
        turns.append({"state": state, "action": list(range(a0, a0 + len(sampled))),
                      "think": [base + q for q in think]})
        if sampled and not last:
            overrides.append((a0 + len(sampled) - 1, sampled[-1]))
        ids += chunk
        pv.append(enc["pixel_values"])
        grids.append(enc["image_grid_thw"])
        mm.append(mt)
        positions.append(rel + pos0)
        pos0 = int((rel + pos0).max()) + 1
        owed = owed_after(r, tok)
    input_ids = torch.tensor([ids], device=dev)
    targets = input_ids[0].clone()
    for p, t in overrides:
        targets[p] = t
    if "window" in snap:
        attn = trim_mask(snap["kv_len"], snap["sink"], snap["window"], starts, len(ids), dev)
    inputs = {"input_ids": input_ids, "pixel_values": torch.cat(pv).to(dev), "image_grid_thw": torch.cat(grids).to(dev),
              "mm_token_type_ids": torch.cat(mm)[None].to(dev), "position_ids": torch.cat(positions, -1).to(dev),
              "past_key_values": frozen_cache(snap["layers"], model.config.get_text_config(), device=dev,
                                              dtype=next(model.parameters()).dtype),
              "use_cache": True}
    if "window" in snap:
        inputs["attention_mask"] = {"full_attention": attn, "linear_attention": None}
    return inputs, turns, targets


def trim_mask(past: int, sink: int, window: int, starts: list[int], n: int, device) -> "torch.Tensor":
    """The full-attention layers' visibility as the streaming actor had it: it
    trims its KV to the sink plus the last `window` tokens after every
    decision, so a token of turn k sees the sink, the `window` tokens before
    the turn started, and the turn so far. (1, 1, n, past + n), True = visible;
    starts: each turn's first index in the window."""
    q = torch.arange(n, device=device)
    k = torch.arange(past + n, device=device)
    turn_start = torch.tensor(starts, device=device)[torch.bucketize(q, torch.tensor(starts, device=device), right=True) - 1]
    lo = past + turn_start - window  # first visible non-sink key
    vis = (k[None] < sink) | ((k[None] >= lo[:, None]) & (k[None] <= past + q[:, None]))
    return vis[None, None]
