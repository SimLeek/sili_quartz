"""Replay the streaming actor's stream: its saved state and its logged turns.

Used by training (a window starts from the actor's state, not from zero) and by
the probes (Replayer feeds a run's logged decisions through a checkpoint exactly
as the actor fed them). Nothing here is training-only.

The streaming actor carries Qwen3.5's state across every decision: the
Gated DeltaNet layers' recurrent and conv states, and the full-attention
layers' KV window (sink + recent turns). `snapshot` copies that state;
`frozen_cache` turns a snapshot into a read-only cache for a training
forward: each layer returns the saved state joined with the window's new
tokens and never writes back. So the forward and the gradient-checkpoint
replay read the same state, and the window's gradient reaches how the
state is read (and stored, within the window); the saved state itself is a
constant. The frozen cache also records the state the forward ends in, so
`continue_snapshot` gives the next turn's snapshot (the per-turn online
learner carries the stream itself, one turn per step).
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
        self.next_conv = self.next_rec = None  # the state after this forward (never read back)

    def update_conv_state(self, conv_states, state_idx: int = 0, **kwargs):
        full = torch.cat([self.conv_states[state_idx].to(conv_states.dtype), conv_states], dim=-1)
        self.next_conv = full[..., -self.conv_kernel_size[state_idx]:].detach()
        return full

    def update_recurrent_state(self, recurrent_states, state_idx: int = 0, **kwargs):
        self.next_rec = recurrent_states.detach()
        return recurrent_states


class _FrozenKV(DynamicLayer):
    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        super().__init__()
        self.keys, self.values = k, v
        self.dtype, self.device = k.dtype, k.device
        self.is_initialized = True
        self.next_k = self.next_v = None  # the KV after this forward (never read back)

    def update(self, key_states, value_states, *args, **kwargs):
        k = torch.cat([self.keys.to(key_states.dtype), key_states], dim=-2)
        v = torch.cat([self.values.to(value_states.dtype), value_states], dim=-2)
        self.next_k, self.next_v = k.detach(), v.detach()
        return k, v


def continue_snapshot(cache: DynamicCache, snap: dict, n_fed: int, next_pos: int, owed: str, n: int) -> dict:
    """The snapshot after a forward from `snap` (through its frozen `cache`) that fed n_fed tokens: the
    recorded end states, the attention KV trimmed to the sink plus the window as the actor trims it."""
    from sili_quartz.streaming.gamescaling import torch_cat_keep

    sink, window = snap["sink"], snap["window"]
    layers = []
    for layer, old in zip(cache.layers, snap["layers"]):
        if "rec" in old:
            layers.append({"conv": layer.next_conv.clone(), "rec": layer.next_rec.clone()})
        else:
            k, v = layer.next_k, layer.next_v
            if k.shape[-2] > sink + window:
                k, v = torch_cat_keep(k, sink, window), torch_cat_keep(v, sink, window)
            layers.append({"k": k.clone(), "v": v.clone()})
    return {**snap, "layers": layers, "next_pos": next_pos, "owed": owed, "n": n,
            "kv_len": min(snap["kv_len"] + n_fed, sink + window)}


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


def stream_window(model, processor, snap: dict, rows: list[dict], frames: list, ttext: str | list[str],
                  think_ids: dict | None = None, exact_tail: bool = False) -> tuple[dict, list[dict], "torch.Tensor"]:
    """The token stream the actor fed for `rows` (the decisions right after the
    snapshot), as one forward's inputs continuing from the snapshot.

    Returns (inputs incl. position_ids and the frozen cache, turns, targets):
    turn k has 'state' (its user turn's last token), 'action' (positions whose
    previous position predicts each sampled action token; the last one is the
    next turn's first position, as the actor never feeds its last sampled
    token) and 'think' (positions of the thought tokens). targets = input ids
    with each turn's last sampled token at its 'action' end, so log-probs are
    of what was sampled. think_ids: {"open": [...], "close": [...], "after_end":
    [...], "end": id} to rebuild thoughts. ttext: one text for every turn, or one per row (the
    query slots before a turn's text depend on the previous frame). exact_tail: feed the last turn as
    the actor did too (its last sampled token owed to the next turn), so the end state continues the
    actor's stream; targets then has one more entry, the last sampled token past the window's end."""
    tok = processor.tokenizer
    dev = model.device
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    owed, pos0 = snap["owed"], snap["next_pos"]
    ids, pv, grids, mm, positions, turns, overrides, starts = [], [], [], [], [], [], [], []
    for k, (r, frame) in enumerate(zip(rows, frames)):
        enc = processor(text=[owed + (ttext if isinstance(ttext, str) else ttext[k])], images=[frame],
                        return_tensors="pt")
        prompt = enc["input_ids"][0].tolist()
        fed, think = [], []
        if r.get("thought") and think_ids:
            th = list(r["thought"])
            start = len(prompt) + len(think_ids["open"])
            think = list(range(start, start + len(th)))
            fed += think_ids["open"] + th + (think_ids["after_end"] if th[-1] == think_ids["end"] else think_ids["close"])
        sampled = list(r.get("sampled") or [])
        last = k == len(rows) - 1 and not exact_tail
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
            overrides.append((a0 + len(sampled) - 1, sampled[-1]))  # = the next turn's first position
        ids += chunk
        pv.append(enc["pixel_values"])
        grids.append(enc["image_grid_thw"])
        mm.append(mt)
        positions.append(rel + pos0)
        pos0 = int((rel + pos0).max()) + 1
        owed = owed_after(r, tok)
    input_ids = torch.tensor([ids], device=dev)
    targets = torch.cat([input_ids[0], input_ids.new_zeros(1)]) if exact_tail else input_ids[0].clone()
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


def first_text(processor, system: str, user_text: str, prefill: str) -> str:
    """The streaming actor's first turn: system prompt, user turn with the image, prefill."""
    from PIL import Image

    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "text", "text": user_text},
                                         {"type": "image", "image": Image.new("RGB", (64, 64))}]},
            {"role": "assistant", "content": [{"type": "text", "text": prefill}]}]
    return processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, continue_final_message=True)


class Replayer:
    """Feeds logged decisions (frame + the actor's sampled tokens, teacher
    forced) through the model one turn at a time, exactly as the streaming
    actor fed them (KV trimmed to sink + window after each turn). For probes
    of the carried state: `step` returns the log-probs of the logged action's
    tokens over `vocab`; `linear_state` / `set_linear_state` read and replace
    the Gated DeltaNet layers' state."""

    def __init__(self, model, processor, system: str, user_text: str, prefill: str, vocab,
                 kv_turns: int | None = None, think_ids: dict | None = None, max_len: int = 8192):
        from sili_quartz.streaming.gamescaling import torch_cat_keep  # noqa: F401  (same trim as the actor)

        self.model, self.proc, self.tok = model, processor, processor.tokenizer
        self.first = first_text(processor, system, user_text, prefill)
        self.turn = turn_text(processor, system, user_text, prefill)
        self.sink = len(self.tok(self.first.split("<|im_start|>user", 1)[0], add_special_tokens=False).input_ids)
        self.vocab = torch.as_tensor(vocab, device=model.device)
        self.vocab_index = {int(t): i for i, t in enumerate(self.vocab.tolist())}
        # the actor's window: kv_turns turns if given, else its whole KV buffer (StreamingPolicy.window_tokens)
        self.kv_turns, self.think_ids, self.max_len = kv_turns, think_ids, max_len
        self.types = model.config.get_text_config().layer_types
        self.reset()

    def reset(self) -> None:
        self.cache, self.next_pos, self.kv_len, self.owed, self.per_turn, self.turns = None, 0, 0, None, None, 0

    @torch.no_grad()
    def step(self, row: dict, frame) -> "torch.Tensor":
        from sili_quartz.streaming.gamescaling import full_window, torch_cat_keep

        dev = self.model.device
        text = self.first if self.cache is None else self.owed + self.turn
        enc = self.proc(text=[text], images=[frame], return_tensors="pt").to(dev)
        prompt = enc["input_ids"][0].tolist()
        fed = []
        if row.get("thought") and self.think_ids:
            th = list(row["thought"])
            fed += self.think_ids["open"] + th + (self.think_ids["after_end"] if th[-1] == self.think_ids["end"]
                                                  else self.think_ids["close"])
        sampled = list(row.get("sampled") or [])
        a_start = len(prompt) + len(fed)
        fed += sampled[:-1]
        ids = torch.tensor([prompt + fed], device=dev)
        mt = torch.cat([enc["mm_token_type_ids"], torch.zeros((1, len(fed)), dtype=enc["mm_token_type_ids"].dtype,
                                                              device=dev)], 1)
        rel, _ = self.model.model.get_rope_index(ids, mm_token_type_ids=mt, image_grid_thw=enc["image_grid_thw"])
        keep = torch.arange(a_start - 1, a_start - 1 + len(sampled), device=dev)
        out = self.model(input_ids=ids, pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"],
                         mm_token_type_ids=mt, position_ids=rel + self.next_pos, past_key_values=self.cache,
                         use_cache=True, logits_to_keep=keep)
        self.cache = out.past_key_values
        n = ids.shape[1]
        self.kv_len += n
        self.next_pos = int((rel + self.next_pos).max()) + 1
        self.turns += 1
        if self.turns == 2:
            self.per_turn = n
        window = (self.kv_turns * (self.per_turn or 300) if self.kv_turns is not None
                  else full_window(self.max_len, self.sink, self.per_turn))
        if self.kv_len > self.sink + window:
            for i, kind in enumerate(self.types):
                if kind != "linear_attention":
                    layer = self.cache.layers[i]
                    layer.keys = torch_cat_keep(layer.keys, self.sink, window)
                    layer.values = torch_cat_keep(layer.values, self.sink, window)
            self.kv_len = self.sink + window
        self.owed = owed_after(row, self.tok)
        return out.logits[0][:, self.vocab].float().log_softmax(-1)  # (len(sampled), |vocab|)

    def target_index(self, row: dict) -> "torch.Tensor":
        return torch.tensor([self.vocab_index.get(int(t), 0) for t in row.get("sampled") or []], device=self.model.device)

    def linear_state(self) -> list[tuple]:
        return [(self.cache.layers[i].conv_states[0].clone(), self.cache.layers[i].recurrent_states[0].clone())
                for i, k in enumerate(self.types) if k == "linear_attention"]

    def set_linear_state(self, state: list[tuple]) -> None:
        it = iter(state)
        for i, k in enumerate(self.types):
            if k == "linear_attention":
                conv, rec = next(it)
                self.cache.layers[i].conv_states[0].copy_(conv)
                self.cache.layers[i].recurrent_states[0].copy_(rec)
