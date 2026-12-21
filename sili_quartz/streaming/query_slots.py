"""Action-aware prediction (TODO_intrinsic_rl.md, 10b): query slots after each action.

The input predictor reads its column at frame t's patches, which come before action t in the
stream, so with causal attention it cannot see the action that changes the screen. Query slots fix
that: at the start of the user turn that follows action t (before frame t+1's tokens), the stream
holds one slot per k x k cell of frame t's merged-patch grid. Each slot's input embedding is frame
t's patch embeddings averaged over its cell (detached: a copy of what was seen, nothing to learn),
so a slot starts as copy and the columns read there (after the action) can predict frame t+1's cell.

The slots are in the stream for the actor and the trainer alike. Qwen3.5's linear-attention layers
carry every earlier token in their state, so tokens that only the trainer had would change what
the policy saw; with the slots in the actor's stream too, both see the same context. Cost per
turn: ceil(h / k) * ceil(w / k) slot tokens (k = 2: about a quarter of the frame's tokens).

Mechanics: the slots are one placeholder token (SLOT_TOKEN) repeated, put in the text. Two forward
pre-hooks: one on the multimodal model records input_ids and image_grid_thw; one on its language
model overwrites the slot rows of inputs_embeds with the pooled embeddings of the frame before
them. In one call (the trainer's window) that frame is the image run just before the slots; in
the actor's streamed calls the slots come before the new frame, so the source is the last frame of
the previous call (kept here; reset() between sessions). Merged patches are taken in raster order
over the (h / 2, w / 2) grid of image_grid_thw.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

SLOT_TOKEN = "<|quad_start|>"  # a special token the game text never uses; its embedding is replaced
# default cell size: 2 x 2 merged patches per slot (about a quarter of a frame's tokens per turn; 1 =
# every patch, exact but doubles the image tokens per turn, which slows each decision)
QUERY_POOL = 2


def merged_grid(thw) -> tuple[int, int]:
    """(rows, cols) of merged patches for one image_grid_thw row (t, h, w) in vision patches."""
    _, h, w = (int(v) for v in thw)
    return h // 2, w // 2


def n_slots(thw, k: int) -> int:
    rows, cols = merged_grid(thw)
    return math.ceil(rows / k) * math.ceil(cols / k)


def pool_cells(x: Tensor, rows: int, cols: int, k: int) -> Tensor:
    """x (rows * cols, d) in raster order -> (ceil(rows / k) * ceil(cols / k), d): each k x k cell's
    mean (edge cells average the patches they have)."""
    g = x.reshape(rows, cols, -1).permute(2, 0, 1)[None].float()
    p = F.avg_pool2d(g, k, stride=k, ceil_mode=True, count_include_pad=False)
    return p[0].permute(1, 2, 0).reshape(-1, x.shape[-1]).to(x.dtype)


def runs_of(ids: list[int], token: int) -> list[tuple[int, int]]:
    """(start, end) of each maximal run of `token` in ids."""
    out, i = [], 0
    while i < len(ids):
        if ids[i] == token:
            j = i
            while j < len(ids) and ids[j] == token:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


class QuerySlots:
    def __init__(self, model, tokenizer, k: int = 2):
        assert k >= 1
        self.k = k
        self.slot_id = tokenizer.convert_tokens_to_ids(SLOT_TOKEN)
        self.image_id = model.config.image_token_id
        self.prev: Tensor | None = None  # pooled embeddings of the last frame of the previous call
        self._plan: dict | None = None
        mm, lm = model.model, model.model.language_model
        self.handles = [mm.register_forward_pre_hook(self._record, with_kwargs=True),
                        lm.register_forward_pre_hook(self._fill, with_kwargs=True)]

    def text(self, thw) -> str:
        """The slot block for a frame of this grid."""
        return SLOT_TOKEN * n_slots(thw, self.k)

    def reset(self) -> None:
        self.prev = None

    def _record(self, _module, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            self._plan = None
            return None
        self._plan = {"ids": ids[0].tolist(), "grid": kwargs.get("image_grid_thw")}
        return None

    def _fill(self, _module, args, kwargs):
        plan, self._plan = self._plan, None  # one use: the decoder's own steps must not reuse it
        emb = kwargs.get("inputs_embeds")
        if plan is None or emb is None:
            return None
        ids, grid = plan["ids"], plan["grid"]
        images = runs_of(ids, self.image_id)
        slots = runs_of(ids, self.slot_id)
        if not slots and not images:
            return None
        pooled = []  # per image run of this call: its pooled cells
        for r, (a, b) in enumerate(images):
            rows, cols = merged_grid(grid[r])
            pooled.append(pool_cells(emb[0, a:b].detach(), rows, cols, self.k))
        if slots:
            emb = emb.clone()
            for a, b in slots:
                before = [r for r, (_, e) in enumerate(images) if e <= a]
                src = pooled[before[-1]] if before else self.prev
                if src is None or src.shape[0] != b - a:
                    raise ValueError(f"query slots at {a}-{b}: no frame of {b - a} cells before them")
                emb[0, a:b] = src.to(emb.dtype)
            kwargs = {**kwargs, "inputs_embeds": emb}
        if pooled:
            self.prev = pooled[-1]
        return args, kwargs

    def slot_runs(self, ids: list[int]) -> list[tuple[int, int]]:
        return runs_of(ids, self.slot_id)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
