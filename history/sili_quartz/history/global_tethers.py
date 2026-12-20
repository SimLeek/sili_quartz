"""HISTORY: lost the track A tournament (kept importable for old arms and searchable).
The first next-input predictors: one global vector per frame (InputTether: from the
state after acting; ChunkTether: per chunk of layers from the last action token). They
never reached copy; superseded by actor_objective.PerTokenTether (1x1 x depth columns).
ChunkTether.chunk0_stats still feeds the empowerment reward.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

class InputTether(nn.Module):
    """The state after acting on frame t predicts frame t+1's input: the mean of
    its image-token embeddings (the model's input layer), detached, standardized
    per dimension by a bank of recent targets. A representation loss only, never
    a reward: it ties the state to the world without paying the policy to make
    the world predictable.

    mode "head": a trainer-side linear readout of the state predicts the input.
    mode "col":  columns of `col_size` neurons, each column's average matched to
                 one value of the input reduced to d_model / col_size values by a
                 fixed random orthogonal projection (not trained).
    The first, global version of the next-input predictor (one vector per frame,
    from the state after acting); superseded by PerTokenTether (1x1 x depth columns,
    raw, no projection), which is what learns. OFFLINE (stored windows), like it."""

    def __init__(self, mode: str = "head", d_model: int = 1024, bank: int = 1024, col_size: int = 8,
                 seed: int = 0):
        super().__init__()
        assert mode in ("head", "col")
        self.mode = mode
        self.head = nn.Linear(d_model, d_model) if mode == "head" else None
        self.col_size = col_size
        if mode == "col":
            assert d_model % col_size == 0
            g = torch.Generator().manual_seed(seed)
            q, _ = torch.linalg.qr(torch.randn(d_model, d_model // col_size, generator=g))
            self.register_buffer("reduce", q)  # (d_model, n_columns), orthonormal columns
        self.bank_size = bank
        self.targets: Tensor | None = None
        self.states: Tensor | None = None

    @staticmethod
    def _z(x: Tensor, ref: Tensor) -> Tensor:
        return (x - ref.mean(0)) / (ref.std(0) + 1e-5)

    def forward(self, state: Tensor, target: Tensor) -> dict:
        """state: (T, d) after acting on each frame; target: (T, d) each frame's
        input. Pairs (state_t, target_t+1)."""
        x, tg = state[:-1].float(), target.detach().float()
        if self.head is None:
            tg = tg @ self.reduce
            x = x.reshape(x.shape[0], -1, self.col_size).mean(-1)  # each column's average
        y, cur = tg[1:], tg[:-1]
        ref_y = y if self.targets is None else torch.cat([self.targets, y], 0)
        yz = self._z(y, ref_y)
        if self.head is not None:
            pred = self.head(x)
        else:
            ref_x = x.detach() if self.states is None else torch.cat([self.states, x.detach()], 0)
            pred = self._z(x, ref_x)
        loss = (pred - yz).pow(2).mean()
        copy = (self._z(cur, ref_y) - yz).pow(2).mean()  # predict t+1's input by t's: the floor to beat
        self.targets = ref_y[-self.bank_size:].detach()
        if self.head is None:
            self.states = ref_x[-self.bank_size:]
        return {"tether_loss": loss, "tether_mse": float(loss), "tether_copy_mse": float(copy)}


class ChunkTether(nn.Module):
    """OFFLINE (stored windows). Superseded by PerTokenTether: this one predicts one global
    vector per frame (the next frame's mean image input) from the last action token, and
    never reached copy in any run. Neural columns across depth. The layers are cut into chunks of `chunk`;
    for each dimension, the average of the chunk's layer outputs at the state
    after acting on frame t must match the chunk's input at frame t+1 (the mean
    over that frame's image tokens, detached). Each layer adds 1/chunk of the
    average, so each can correct it. Standardized per dimension by banks of
    recent values, as InputTether. A representation loss only, never a reward.

    hs: hidden states as the model returns them, hs[i] = input of layer i,
    hs[i + 1] = its output."""

    def __init__(self, n_layers: int, chunk: int = 4, bank: int = 1024, n_tethered: int | None = None):
        """n_tethered: tether only the first n chunks (the input side), leaving the
        chunks nearest the output to the policy; default all."""
        super().__init__()
        assert n_layers % chunk == 0
        self.chunk, self.bank_size = chunk, bank
        self.n_chunks = n_layers // chunk if n_tethered is None else min(n_tethered, n_layers // chunk)
        self.bx: list[Tensor | None] = [None] * self.n_chunks
        self.by: list[Tensor | None] = [None] * self.n_chunks
        self.bc: Tensor | None = None  # chunk 1's current-frame inputs, aligned with bx[0], by[0]

    @staticmethod
    def _z(x: Tensor, ref: Tensor) -> Tensor:
        return (x - ref.mean(0)) / (ref.std(0) + 1e-5)

    def chunk0_stats(self) -> dict | None:
        """Chunk 1 (the one tied to the raw input), from the banks: the
        prediction's mean and std (to standardize a new prediction), sigma2 =
        per-dimension squared error of the standardized prediction, and
        "ready" = its mean error is below the copy baseline's (predicting the
        next frame's input by the current one)."""
        if self.bx[0] is None or self.bx[0].shape[0] < 2:
            return None
        bx, by, bc = self.bx[0], self.by[0], self.bc
        mx, sx = bx.mean(0), bx.std(0) + 1e-5
        zx, zy = (bx - mx) / sx, self._z(by, by)
        sigma2 = (zx - zy).pow(2).mean(0)
        copy = float((self._z(bc, by) - zy).pow(2).mean())
        return {"mean_x": mx, "std_x": sx, "sigma2": sigma2, "mse": float(sigma2.mean()), "copy_mse": copy,
                "ready": float(sigma2.mean()) < copy}

    def forward(self, hs, after: list[int], runs: list[tuple[int, int]]) -> dict:
        losses, mses, copies = [], [], []
        for c in range(self.n_chunks):
            lo = c * self.chunk
            out = torch.stack([hs[lo + k + 1][0, after] for k in range(self.chunk)]).mean(0).float()
            inp = torch.stack([hs[lo][0, a:b].mean(0) for a, b in runs]).detach().float()
            x, y, cur = out[:-1], inp[1:], inp[:-1]
            ref_x = x.detach() if self.bx[c] is None else torch.cat([self.bx[c], x.detach()], 0)
            ref_y = y if self.by[c] is None else torch.cat([self.by[c], y], 0)
            yz = self._z(y, ref_y)
            loss = (self._z(x, ref_x) - yz).pow(2).mean()
            losses.append(loss)
            mses.append(round(float(loss), 4))
            copies.append(round(float((self._z(cur, ref_y) - yz).pow(2).mean()), 4))
            self.bx[c], self.by[c] = ref_x[-self.bank_size:], ref_y[-self.bank_size:].detach()
            if c == 0:
                ref_c = cur if self.bc is None else torch.cat([self.bc, cur], 0)
                self.bc = ref_c[-self.bank_size:]
        total = torch.stack(losses).mean()
        return {"tether_loss": total, "tether_mse": float(total), "tether_copy_mse": sum(copies) / len(copies),
                "tether_chunk_mse": mses, "tether_chunk_copy_mse": copies}


