"""Track A objective parts (A.10): predictive information of the agent's own stream,
the health floor and the dual that sets the energy dose.

Stream features, per turn t of a replayed conversation (one turn = one frame
and the 200 ms action chunk chosen for it):
- s_t: the centre block's state (`layers[12]` output) at the end of the user
  turn, i.e. after seeing frame t and before acting;
- a_t: the mean `layers[12]` state over the action chunk's tokens.
Both are projected to d <= 64 by trainer-side linear maps (not part of the
model).

A1:      I(past; future) with past_t = [s_t, a_t], future_t = s_{t+1}.
A1-act:  past_t = s_t.
A2:      past_t = a_t (empowerment-like: actions to the next state).
A3:      past_t = region A (layers[6]) state, future_t = region B (layers[18])
         state at t+1.

The estimate is gaussian_bc (bias-corrected Gaussian, the benched primary)
over a bank of recent detached pairs plus the current window's pairs, which
carry the gradient (the representation term). The pointwise value
log p(f|p) - log p(f) under the same Gaussian fit is each chunk's reward for
the policy-gradient term.

Health: the participation ratio (PR) of the centre-block states over the
window's tokens. Floor = 0.8 x its value over the first steps. The dual
lambda <- max(0, lambda + eta * (floor - PR) / floor) is the energy dose
(1 = TRACK_A_COSTS, 0.03 x the P0c text dose; capped at 1.5) and weights the health penalty in the loss.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from sili_quartz.energy_hooks import mean_abs_outputs
from sili_quartz.energy_scan import ScanEnergy, ScanSite

# --- energy sites (same as the P0c runs: MLP activation and attention output per layer) ---

P0C_COSTS = (0.03, 0.01)
# Track A's dose unit: 0.03 x P0c, the largest dose at which the model's free
# reasoning (thinking mode, 5-turn history) stays clean: no junk characters and
# every action parses at <= 0.03 x; first junk at 0.05 x; 5/15 parse at 0.1 x.
# Actions alone (restricted vocabulary) still parse at 0.1 x, which hid the damage.
TRACK_A_COSTS = (0.0009, 0.0003)
DECAY_DIV = 40.0


def site_modules(model) -> tuple[list[nn.Module], list[nn.Module]]:
    layers = model.model.language_model.layers
    mlp = [layer.mlp.act_fn for layer in layers]
    attn = [getattr(layer, "linear_attn", None) or layer.self_attn for layer in layers]
    return mlp, attn


@torch.no_grad()
def measure_site_means(model, run) -> tuple[list[float], list[float]]:
    mlp, attn = site_modules(model)
    means = mean_abs_outputs(mlp + attn, run)
    return means[: len(mlp)], means[len(mlp):]


def io_modules(model) -> list[nn.Module]:
    """Input neurons: the token embeddings and the vision merger's output (image tokens)."""
    return [model.model.language_model.embed_tokens, model.model.visual.merger]


@torch.no_grad()
def measure_io_means(model, run) -> list[float]:
    return mean_abs_outputs(io_modules(model), run)


def choice_columns(tok, vocab: list[int]) -> list[int]:
    """Columns of the action vocabulary that choose something (digits, '-', key
    names), not format: separators, spaces, the end tag and end of turn. Energy
    drains always-on neurons, so format tokens would be shut off and actions
    would stop parsing."""
    cols = []
    for j, t in enumerate(vocab):
        text = tok.decode([t], skip_special_tokens=False)
        core = text.strip()
        if not core or core == ";" or "<" in text or ">" in text or t == tok.eos_token_id:
            continue
        cols.append(j)
    return cols


def make_energy(model, mlp_means, attn_means, costs=TRACK_A_COSTS, decay_div=DECAY_DIV,
                io_means=None, n_choice: int = 0, col: int = 0) -> ScanEnergy:
    """Every site is scaled to its layer's MLP activations, so a cost is the same dose everywhere.
    io_means: also the input neurons (io_modules). n_choice > 0: also an output site over
    the action-choice probabilities (`output_energy`), scaled so a uniform spread is 1."""
    mlp, attn = site_modules(model)
    sites = [ScanSite(m, ref, 1.0, costs[0]) for m, ref in zip(mlp, mlp_means)]
    sites += [ScanSite(m, ref, mean / ref, costs[1]) for m, mean, ref in zip(attn, attn_means, mlp_means)]
    ref = sum(mlp_means) / len(mlp_means)
    if io_means is not None:
        emb, merger = io_modules(model)
        sites += [ScanSite(emb, ref, io_means[0] / ref, costs[1]),
                  ScanSite(merger, ref, io_means[1] / ref, costs[1], flat_tokens=True)]
    out_index = None
    if n_choice:
        out_index = len(sites)
        sites.append(ScanSite(nn.Identity(), 1.0, 1.0 / n_choice, costs[0]))
    energy = ScanEnergy(sites, decay_div=decay_div, col=col)
    energy.out_index = out_index
    return energy


def output_energy(energy: ScanEnergy, logits: Tensor, cols: Tensor) -> Tensor:
    """Energy on the output neurons: the probabilities of the action-choice columns
    `cols` of `logits` (..., V) over the action vocabulary, as one sequence over the
    leading dims. Kept probabilities pass (with gradient), fired ones are set to
    2 / n_choice, shut-off ones to near 0; returns logits on the same normalizer."""
    if getattr(energy, "out_index", None) is None or not energy.enabled:
        return logits
    shape = logits.shape
    flat = logits.reshape(-1, shape[-1]).float()
    lse = flat.logsumexp(-1, keepdim=True)
    p = (flat - lse).exp()[:, cols]
    p2 = energy.apply(energy.out_index, p[None])[0]
    out = flat.clone()
    out[:, cols] = p2.clamp_min(1e-12).log() + lse
    return out.reshape(shape).to(logits.dtype)


def decoder_attn_post(energy: ScanEnergy, n_layers: int):
    """For GraphDecoder.attn_post: energy on layer i's attention output (site n_layers + i)."""
    def post(i, x):
        return energy.apply(n_layers + i, x) if energy.enabled else x
    return post


# --- Gaussian predictive information ---------------------------------------------------------

def _logdet_cov(x: Tensor) -> Tensor:
    xc = x - x.mean(0, keepdim=True)
    cov = xc.T @ xc / (x.shape[0] - 1)
    cov = cov + 1e-5 * torch.eye(cov.shape[0], device=x.device, dtype=x.dtype)
    return torch.linalg.slogdet(cov)[1]


def wishart_bias(d: int, n: int) -> float:
    i = torch.arange(1, d + 1, dtype=torch.float64)
    return float(torch.special.digamma((n - i) / 2).sum() + d * math.log(2 / (n - 1)))


def gaussian_bc(x: Tensor, y: Tensor) -> Tensor:
    """Bias-corrected Gaussian MI in nats; differentiable in x and y."""
    n, dx, dy = x.shape[0], x.shape[1], y.shape[1]
    raw = 0.5 * (_logdet_cov(x) + _logdet_cov(y) - _logdet_cov(torch.cat([x, y], 1)))
    return raw - 0.5 * (wishart_bias(dx, n) + wishart_bias(dy, n) - wishart_bias(dx + dy, n))


@torch.no_grad()
def pointwise_mi(xb: Tensor, yb: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """log p(y|x) - log p(y) for the rows of (x, y), under the Gaussian fitted to (xb, yb)."""
    xy = torch.cat([xb, yb], 1).double()
    mu = xy.mean(0)
    cov = torch.cov(xy.T) + 1e-5 * torch.eye(xy.shape[1], dtype=torch.float64, device=xy.device)
    dx = xb.shape[1]
    sxx, sxy, syy = cov[:dx, :dx], cov[:dx, dx:], cov[dx:, dx:]
    w = torch.linalg.solve(sxx, sxy)  # (dx, dy)
    s_res = syy - sxy.T @ w
    xc, yc = x.double() - mu[:dx], y.double() - mu[dx:]
    r_cond = yc - xc @ w

    def logn(r, s):
        L = torch.linalg.cholesky(s)
        z = torch.cholesky_solve(r.T, L).T
        return -0.5 * ((r * z).sum(1) + 2 * torch.log(torch.diagonal(L)).sum())

    return (logn(r_cond, s_res) - logn(yc, syy)).float()


class PredictiveInfo(nn.Module):
    """Projections, the pair bank and the estimate for one arm. The bank keeps
    raw (d_model) features of recent pairs and is re-projected every step, so
    it never goes stale as the projections train."""

    PAST = {"A1": ("s", "a"), "A1-act": ("s",), "A1+self": ("s", "a"), "A1-lam": ("s", "a"),
            "A1+bored": ("s", "a"), "A2": ("a",), "A3": ("rA",)}

    def __init__(self, arm: str = "A1", d_model: int = 1024, d: int = 32, bank: int = 1024):
        super().__init__()
        self.arm = arm
        self.past_parts = self.PAST[arm]
        self.fut_key = "rB" if arm == "A3" else "s"
        self.proj = nn.ModuleDict({k: nn.Linear(d_model, d) for k in ("s", "a", "rA", "rB")})
        self.self_head = nn.Linear(d, d) if arm == "A1+self" else None
        self.d, self.bank_size = d, bank
        self.bank: dict[str, Tensor] | None = None  # raw past parts + "future"
        self.noise_seed = 0

    def ready(self) -> bool:
        """Enough banked pairs for a covariance in the joint dimension."""
        dx = self.d * len(self.past_parts)
        return self.bank is not None and self.bank["future"].shape[0] >= 2 * (dx + self.d)

    @property
    def bank_rows(self) -> int:
        return 0 if self.bank is None else self.bank["future"].shape[0]

    def _project(self, raw: dict[str, Tensor], ref: dict[str, Tensor] | None = None,
                 noise: bool = True) -> tuple[Tensor, Tensor]:
        """Project, standardize each dimension by the bank's statistics (ref), and add
        unit Gaussian noise: the estimate is then the MI of a noisy channel, at most
        1/2 log 2 nats per dimension, so a static (near-deterministic) code cannot
        drive it to infinity."""
        ref = raw if ref is None else ref

        def code(k_list, r_src, r_ref, stream):
            z = torch.cat([self.proj[k](r_src[k].float()) for k in k_list], 1)
            zr = torch.cat([self.proj[k](r_ref[k].float()) for k in k_list], 1)
            z = (z - zr.mean(0)) / (zr.std(0) + 1e-5)
            if noise:
                g = torch.Generator(device=z.device).manual_seed(2 * self.noise_seed + stream)
                z = z + torch.randn(z.shape, generator=g, device=z.device)
            return z

        x = code(self.past_parts, raw, ref, 0)
        fut = {self.fut_key: raw["future"]}
        fut_ref = {self.fut_key: ref["future"]}
        y = code((self.fut_key,), fut, fut_ref, 1)
        return x, y

    def forward(self, feats: dict[str, Tensor]) -> dict:
        """feats: name -> (T, d_model) for consecutive turns."""
        raw = {k: feats[k][:-1] for k in self.past_parts}
        raw["future"] = feats[self.fut_key][1:]
        out = {"pairs": raw["future"].shape[0]}
        self.noise_seed += 1
        if not self.ready():
            out["mi"] = None
            out["reward"] = torch.zeros(out["pairs"], device=raw["future"].device)
        else:
            both = {k: torch.cat([self.bank[k], raw[k]], 0) for k in raw}
            xa, ya = self._project(both)
            nb = self.bank["future"].shape[0]
            xb, yb, x, y = xa[:nb], ya[:nb], xa[nb:], ya[nb:]
            out["mi"] = gaussian_bc(xa, ya)
            out["reward"] = pointwise_mi(xb.detach(), yb.detach(), x.detach(), y.detach())
        if self.self_head is not None:
            a = self.proj["a"](feats["a"].float())
            s_ = self.proj["s"](feats["s"].float())
            out["self_loss"] = (self.self_head(s_[:-1]) - a[1:].detach()).pow(2).mean()
        self._push({k: v.detach() for k, v in raw.items()})
        return out

    def _push(self, raw: dict[str, Tensor]) -> None:
        if self.bank is None:
            self.bank = raw
        else:
            self.bank = {k: torch.cat([self.bank[k], v], 0)[-self.bank_size:] for k, v in raw.items()}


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


def image_runs(ids: list[int], image_token: int, states: list[int]) -> list[tuple[int, int]]:
    """For each user-turn end in `states`, the (start, end) of the last run of
    image tokens before it."""
    runs, start = [], None
    for i, t in enumerate(ids + [-1]):
        if t == image_token and start is None:
            start = i
        elif t != image_token and start is not None:
            runs.append((start, i))
            start = None
    return [[r for r in runs if r[1] <= s][-1] for s in states]


def image_means(ids: list[int], embeds: Tensor, image_token: int, states: list[int]) -> Tensor:
    """Mean input embedding over each turn's image tokens."""
    return torch.stack([embeds[a:b].mean(0) for a, b in image_runs(ids, image_token, states)])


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


class PerTokenTether(nn.Module):
    """1x1 x depth columns. For each image token p (one merged 28x28 patch) and each
    chunk of `chunk` layers: the average of the chunk's layer outputs at p on frame t
    must match the chunk's input at the same p on frame t+1 (detached). Copy (the
    chunk's input at p on frame t) is the baseline: on mostly still frames it is
    nearly right, and what the columns learn on top of it is local change.
    Standardized per dimension by banks of recent token rows, as ChunkTether.
    weight "change": each token's squared error is weighted by how much that token
    changed between the frames (standardized copy error), plus a floor, so regions
    that did not change barely train. A representation loss only, never a reward."""

    def __init__(self, n_layers: int, chunk: int = 4, bank: int = 8192, n_tethered: int | None = None,
                 weight: str = "change", floor: float = 0.1, top: float = 0.1, col_size: int = 1,
                 d_model: int = 1024, seed: int = 0, model: nn.Module | None = None, norm: str = "bank"):
        """col_size > 1: neural columns across width too. Each group of col_size neurons
        (averaged over the chunk's layers) carries one value: the input reduced to
        d_model / col_size values by a fixed random orthogonal projection (not trained),
        so single neurons stay free and only each group's average is tied to the input."""
        super().__init__()
        assert n_layers % chunk == 0 and weight in ("uniform", "change")
        self.chunk, self.bank_size, self.weight, self.floor, self.top = chunk, bank, weight, floor, top
        self.n_chunks = n_layers // chunk if n_tethered is None else min(n_tethered, n_layers // chunk)
        assert norm in ("bank", "none")
        self.norm = norm  # "none": raw vectors compared as they are, loss relative to copy's error
        self.col_size = col_size
        # model given: the columns are made of the MLP hidden units (the down projection's
        # input, act(gate) * up, after energy), the same neurons energy acts on, instead of
        # residual-stream coordinates (which have no privileged basis)
        self.units = None
        if model is not None:
            layers = model.model.language_model.layers
            width = layers[0].mlp.down_proj.in_features
            self.units = {}
            for i, layer in enumerate(layers):
                layer.mlp.down_proj.register_forward_pre_hook(self._keep(i))
        else:
            width = d_model
        assert width % col_size == 0
        if col_size > 1 or model is not None:
            g = torch.Generator().manual_seed(seed)
            q, _ = torch.linalg.qr(torch.randn(d_model, width // col_size, generator=g))
            self.register_buffer("reduce", q)
        else:
            self.reduce = None
        self.bx: list[Tensor | None] = [None] * self.n_chunks
        self.by: list[Tensor | None] = [None] * self.n_chunks

    def _keep(self, i: int):
        def hook(_module, args):
            if self.units is not None and i < self.n_chunks * self.chunk:
                self.units[i] = args[0]
        return hook

    @staticmethod
    def _z(x: Tensor, ref: Tensor) -> Tensor:
        return (x - ref.mean(0)) / (ref.std(0) + 1e-5)

    def forward(self, hs, runs: list[tuple[int, int]]) -> dict | None:
        """OFFLINE: trains on a stored, replayed window, where frame t+1 is already in the
        sequence. An online version (live, without replay) must keep each frame's column
        prediction until the next frame arrives, then compare and backprop; it gets its own name.

        hs: hidden states as the model returns them (hs[i] = layer i's input, (1, L, d)).
        runs: (start, end) token positions of each turn's image tokens, in turn order."""
        # consecutive frames (t, t+1) with the same number of image tokens (same resolution)
        pairs = [(runs[i], runs[i + 1]) for i in range(len(runs) - 1)
                 if runs[i][1] - runs[i][0] == runs[i + 1][1] - runs[i + 1][0]]
        if not pairs:
            return None
        # every frame-t image token position, all pairs concatenated: (pairs * tokens per frame,)
        cur_idx = torch.cat([torch.arange(a, b) for (a, b), _ in pairs]).to(hs[0].device)
        # the same patch's position in frame t+1, aligned element by element with cur_idx
        nxt_idx = torch.cat([torch.arange(a, b) for _, (a, b) in pairs]).to(hs[0].device)
        losses, mses, copies, top_mses, top_copies, raw_copy = [], [], [], [], [], []
        for c in range(self.n_chunks):
            lo = c * self.chunk
            # the column: each frame-t patch's token vector averaged over the chunk's layer outputs
            # (hs[lo+1] .. hs[lo+chunk]), (patches, d); MLP hidden units instead with units="mlp"
            if self.units is not None:
                x = torch.stack([self.units[lo + k][0, cur_idx] for k in range(self.chunk)]).mean(0).float()
            else:
                x = torch.stack([hs[lo + k + 1][0, cur_idx] for k in range(self.chunk)]).mean(0).float()
            # the target: the chunk's input (hs[lo]) at the same patch on frame t+1, detached
            y = hs[lo][0, nxt_idx].detach().float()
            # copy, the baseline: the chunk's input at the patch on frame t
            cur = hs[lo][0, cur_idx].detach().float()
            if self.reduce is not None:
                x = x.reshape(x.shape[0], -1, self.col_size).mean(-1)  # each width column's average
                y, cur = y @ self.reduce, cur @ self.reduce
            ref_x = x.detach() if self.bx[c] is None else torch.cat([self.bx[c], x.detach()], 0)
            ref_y = y if self.by[c] is None else torch.cat([self.by[c], y], 0)
            # norm "none" (the design, what runs): plain averages compared with the input as they are.
            # norm "bank" (inherited from ChunkTether): each side z-scored per dimension by its own bank
            # of recent values; it rescaled the column's copy-like part and did not learn per token
            if self.norm == "none":
                se = (x - y).pow(2).mean(1)
                ce = (cur - y).pow(2).mean(1)
                scale = ce.mean().detach() + 1e-9  # so 1.0 = as good as copy, per chunk
                raw_copy.append(round(float(scale), 4))  # copy's own error in raw units: shows input drift
                se, ce = se / scale, ce / scale
            else:
                yz, cz = self._z(y, ref_y), self._z(cur, ref_y)
                se = (self._z(x, ref_x) - yz).pow(2).mean(1)  # per token
                ce = (cz - yz).pow(2).mean(1)
            if self.weight == "change":
                w = ce / (ce.mean() + 1e-9) + self.floor
                loss = (w * se).sum() / w.sum()
            else:
                loss = se.mean()
            k = max(1, int(self.top * ce.numel()))
            top = ce.topk(k).indices
            losses.append(loss)
            mses.append(round(float(se.mean()), 4))
            copies.append(round(float(ce.mean()), 4))
            top_mses.append(round(float(se[top].mean()), 4))
            top_copies.append(round(float(ce[top].mean()), 4))
            self.bx[c] = ref_x[-self.bank_size:]
            self.by[c] = ref_y[-self.bank_size:].detach()
        total = torch.stack(losses).mean()
        return {"tether_loss": total, "tether_mse": float(np.mean(mses)), "tether_copy_mse": float(np.mean(copies)),
                "tether_chunk_mse": mses, "tether_chunk_copy_mse": copies,
                "tether_top_mse": top_mses, "tether_top_copy_mse": top_copies, "tether_tokens": int(cur_idx.numel()),
                **({"tether_raw_copy_mse": raw_copy} if raw_copy else {})}


class OutputTether(nn.Module):
    """The output side of the depth columns. The output neurons decide the
    actual output, as the input is the actual input; the last chunk's layers
    should also average to it. At each emitted action token, the average of
    the last `chunk` layer outputs at the position that predicted it must match
    that token's embedding (the output head is tied to the input embeddings),
    detached, standardized per dimension by banks of recent values. A
    representation loss only, never a reward."""

    def __init__(self, n_layers: int, chunk: int = 4, bank: int = 4096):
        super().__init__()
        self.lo, self.chunk, self.bank_size = n_layers - chunk, chunk, bank
        self.bx: Tensor | None = None
        self.by: Tensor | None = None

    def forward(self, hs, positions: list[int], emitted: Tensor) -> dict:
        """positions: indices of emitted tokens; emitted: (P, d) their embeddings."""
        pred_at = [q - 1 for q in positions]
        x = torch.stack([hs[self.lo + k + 1][0, pred_at] for k in range(self.chunk)]).mean(0).float()
        y = emitted.detach().float()
        ref_x = x.detach() if self.bx is None else torch.cat([self.bx, x.detach()], 0)
        ref_y = y if self.by is None else torch.cat([self.by, y], 0)
        z = lambda v, r: (v - r.mean(0)) / (r.std(0) + 1e-5)  # noqa: E731
        loss = (z(x, ref_x) - z(y, ref_y)).pow(2).mean()
        self.bx, self.by = ref_x[-self.bank_size:], ref_y[-self.bank_size:]
        return {"tether_out_loss": loss, "tether_out_mse": float(loss)}


def energy_drive(trace: dict, runs: list[tuple[int, int]], weights: dict | None = None) -> list[float]:
    """Homeostatic drive per frame from ScanEnergy.trace (site -> (T,)), averaged over the
    frame's image tokens and over the sites (weighted by `weights`, site -> weight, if given).
    With trace_mode "setpoint" the trace is each position's mean |energy - setpoint|: the
    setpoint distance, the energy reward. With "share" (the older reward) it is the share of
    neurons energy had to force or shut off."""
    sites = list(trace)
    w = {k: (weights or {}).get(k, 1.0) for k in sites}
    total = sum(w.values()) or 1.0
    return [float(sum(w[k] * trace[k][a:b].mean() for k in sites) / total) for a, b in runs]


def setpoint_site_weights(n_layers: int, mode: str = "middle") -> dict[int, float]:
    """Weights for the MLP (index l) and attention (index n_layers + l) energy sites of layer l.
    middle: a sine bump peaking at the middle layers (the most abstract, away from the input and
    the output); depth: rising with depth; uniform: equal."""
    import math as _m

    def w(l: int) -> float:
        if mode == "middle":
            return _m.sin(_m.pi * (l + 0.5) / n_layers)
        if mode == "depth":
            return (l + 1) / n_layers
        return 1.0

    return {l: w(l) for l in range(n_layers)} | {n_layers + l: w(l) for l in range(n_layers)}


class CovControl:
    """Clip-Cov and KL-Cov (Cui et al. 2025, "The Entropy Mechanism of RL for
    Reasoning LMs"): policy entropy falls with the covariance between a token's
    log-prob and its advantage, so act only on the tokens that drive it.

    Per token: cov = (log pi - mean) * (A - mean), means over the step's tokens,
    current log-probs (detached). The paper selects a fraction of a batch of
    millions of tokens; with ~10^2 tokens per step that is 0, so the same
    fraction k is held over a rolling window of recent covariances instead:
    tokens above the window's (1 - k) quantile are selected.
    - "kl": selected tokens get + kl_coef * |log pi - log pi_old| on their PPO loss
      (the paper's code; Eq. 14 writes KL(old || new)). Paper: k = 2e-3, coef 1.
    - "clip": selected tokens lose their PPO gradient with probability clip_prob
      (paper: 2e-4 of all tokens, i.e. a tenth of a top-2e-3 band)."""

    def __init__(self, mode: str, k: float = 2e-3, kl_coef: float = 1.0, clip_prob: float = 0.1,
                 window: int = 32768, seed: int = 0):
        assert mode in ("kl", "clip")
        self.mode, self.k, self.kl_coef, self.clip_prob, self.window = mode, k, kl_coef, clip_prob, window
        self.buf = torch.empty(0)
        self.gen = torch.Generator().manual_seed(seed)

    def select(self, logp: Tensor, adv: Tensor) -> tuple[Tensor, float | None]:
        """logp, adv: (N,) for the step's tokens. Returns the selection mask and the threshold."""
        lp = logp.detach().float()
        cov = (lp - lp.mean()) * (adv.float() - adv.float().mean())
        self.buf = torch.cat([self.buf, cov.cpu()])[-self.window:]
        if self.buf.numel() < 1.0 / self.k:  # too few tokens yet for a top-k fraction to mean anything
            return torch.zeros_like(cov, dtype=torch.bool), None
        thr = float(torch.quantile(self.buf, 1.0 - self.k))
        return cov > thr, thr

    def apply(self, pg: Tensor, logp: Tensor, old_logp: Tensor, mask: Tensor) -> Tensor:
        """pg: (N,) per-token PPO losses; returns them with the control applied."""
        if not bool(mask.any()):
            return pg
        if self.mode == "kl":
            return pg + self.kl_coef * (logp - old_logp).abs() * mask
        drop = mask & (torch.rand(mask.shape, generator=self.gen) < self.clip_prob).to(mask.device)
        return torch.where(drop, pg.detach(), pg)


class EpisodicNovelty:
    """Episodic novelty on internal features (a poor-estimate memory standing
    in for the hippocampus, TODO 4). A frame's novelty is the mean distance of
    its representation to its k nearest neighbours among *earlier* frames in a
    rolling memory, divided by the running mean of that distance (k = 10 as
    in Never Give Up, Badia et al. 2020). The memory is keyed by decision
    number: replayed windows overlap, so each frame is stored once, and only
    frames from earlier decisions count as neighbours. Joint: it compares
    whole representations, which per-neuron energy cannot
    (bend_proofs/energy_vs_episodic_novelty)."""

    def __init__(self, k: int = 10, memory: int = 2048):
        self.k, self.memory = k, memory
        self.bank: Tensor | None = None
        self.ids: Tensor | None = None
        self.n, self.mean = 0, 0.0

    def __call__(self, frames: Tensor, ids: list[int]) -> list[float]:
        """frames: (T, d) detached representations; ids: their decision numbers."""
        x = torch.nn.functional.normalize(frames.detach().float(), dim=1).cpu()
        out = []
        for row, i in zip(x, ids):
            earlier = None if self.bank is None else self.bank[self.ids < i]
            if earlier is not None and earlier.shape[0] >= self.k:
                d = (1 - earlier @ row).clamp(min=0)  # cosine distance
                knn = float(d.topk(self.k, largest=False).values.mean())
                self.n += 1
                self.mean += (knn - self.mean) / self.n
                out.append(knn / self.mean if self.mean > 0 else 0.0)
            else:
                out.append(0.0)
            if self.ids is None or not bool((self.ids == i).any()):
                self.bank = row[None] if self.bank is None else torch.cat([self.bank, row[None]])
                self.ids = torch.tensor([i]) if self.ids is None else torch.cat([self.ids, torch.tensor([i])])
                if self.bank.shape[0] > self.memory:
                    keep = self.ids.argsort()[-self.memory:]  # keep the newest decisions
                    self.bank, self.ids = self.bank[keep], self.ids[keep]
        return out


class RNDNovelty(nn.Module):
    """Random network distillation (Burda et al. 2018) on internal features.
    A fixed random network and a trained predictor (both d -> hidden -> out)
    read the frame representation, standardized by running statistics; the
    predictor's error on a frame is its novelty, divided by the running
    standard deviation of the errors. `loss` trains the predictor."""

    def __init__(self, d: int = 1024, hidden: int = 256, out: int = 64, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 77)

        def mlp():
            return nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, out))
        self.target, self.predictor = mlp(), mlp()
        with torch.no_grad():
            for p in self.target.parameters():
                p.copy_(torch.randn(p.shape, generator=g) / max(1, p.shape[-1]) ** 0.5)
        self.target.requires_grad_(False)
        self.n = 0
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("m2", torch.ones(d))
        self.err_n, self.err_mean, self.err_m2 = 0, 0.0, 0.0

    def forward(self, frames: Tensor) -> tuple[list[float], Tensor]:
        x = frames.detach().float()
        for row in x:  # running mean/variance of the inputs (Welford)
            self.n += 1
            delta = row - self.mu
            self.mu += delta / self.n
            self.m2 += delta * (row - self.mu)
        z = ((x - self.mu) / (self.m2 / max(1, self.n)).sqrt().clamp(min=1e-6)).clamp(-5, 5)
        err = (self.predictor(z) - self.target(z)).pow(2).mean(1)
        out = []
        for e in err.detach().tolist():
            self.err_n += 1
            delta = e - self.err_mean
            self.err_mean += delta / self.err_n
            self.err_m2 += delta * (e - self.err_mean)
            sd = (self.err_m2 / self.err_n) ** 0.5 if self.err_n > 1 else 1.0
            out.append(e / sd if sd > 0 else 0.0)
        return out, err.mean()


class RewardMix:
    """Combine several drives without weights: each drive's per-action rewards
    are standardized by that drive's own running mean and standard deviation
    (over every value it has produced), then summed. Every drive then
    contributes on the same scale whatever its raw units. Equal weighting is
    itself a choice; it is the knob-free starting point."""

    def __init__(self):
        self.stats: dict[str, list[float]] = {}  # name -> [n, mean, m2]

    def __call__(self, per_drive: dict[str, dict[int, float]]) -> dict[int, float]:
        if len(per_drive) == 1:
            return next(iter(per_drive.values()))
        keys = set.intersection(*(set(r) for r in per_drive.values())) if per_drive else set()
        out = {k: 0.0 for k in keys}
        for name, r in per_drive.items():
            st = self.stats.setdefault(name, [0, 0.0, 0.0])
            for v in r.values():
                st[0] += 1
                d = v - st[1]
                st[1] += d / st[0]
                st[2] += d * (v - st[1])
            sd = (st[2] / st[0]) ** 0.5 if st[0] > 1 else 1.0
            for k in keys:
                out[k] += (r[k] - st[1]) / sd if sd > 0 else 0.0
        return out


def input_share(hs, chunk: int) -> Tensor:
    """Per chunk: how much of the chunk's output still points along its input,
    cos^2(mean of the chunk's layer outputs, chunk input), averaged over tokens.
    1 = the chunk only copies its input; differentiable."""
    out = []
    for lo in range(0, len(hs) - 1, chunk):
        inp = hs[lo][0].float()
        avg = torch.stack([hs[lo + k + 1][0] for k in range(chunk)]).mean(0).float()
        out.append(torch.nn.functional.cosine_similarity(avg, inp, dim=-1).pow(2).mean())
    return torch.stack(out)


# --- health and the dual ------------------------------------------------------------------------

def participation_ratio(h: Tensor) -> Tensor:
    """(sum lambda)^2 / sum lambda^2 of the covariance of h's rows (tokens); differentiable."""
    hc = h.float() - h.float().mean(0, keepdim=True)
    g = hc @ hc.T  # tokens x tokens: same nonzero eigenvalues, cheaper when tokens < width
    return g.diagonal().sum() ** 2 / (g * g).sum()


class Dual:
    """lambda <- max(0, lambda + eta * (floor - health) / floor); floor = frac x early health.

    two_sided: also a ceiling at early health / frac, with its own multiplier
    lambda_hi <- max(0, lambda_hi + eta * (health - ceiling) / ceiling), so a push
    up from the floor cannot run away (a thermostat, not a heater)."""

    def __init__(self, frac: float = 0.8, eta: float = 0.05, warmup: int = 20, lam_max: float = 1.5,
                 enabled: bool = True, two_sided: bool = False):
        self.frac, self.eta, self.warmup, self.lam_max, self.enabled = frac, eta, warmup, lam_max, enabled
        self.two_sided = two_sided
        self.early: list[float] = []
        self.floor: float | None = None
        self.ceiling: float | None = None
        self.lam = 0.0
        self.lam_hi = 0.0

    def update(self, health: float) -> float:
        if self.floor is None:
            self.early.append(health)
            if len(self.early) >= self.warmup:
                mean = sum(self.early) / len(self.early)
                self.floor = self.frac * mean
                if self.two_sided:
                    self.ceiling = mean / self.frac
            return self.lam
        if self.enabled:
            self.lam = min(self.lam_max, max(0.0, self.lam + self.eta * (self.floor - health) / self.floor))
            if self.ceiling is not None:
                self.lam_hi = min(self.lam_max, max(0.0, self.lam_hi + self.eta * (health - self.ceiling) / self.ceiling))
        return self.lam

    def penalty(self, health):
        """The loss term: lambda * relu(floor - h) / floor [+ lambda_hi * relu(h - ceiling) / ceiling]."""
        if self.floor is None:
            return health * 0.0
        out = self.lam * torch.relu(self.floor - health) / self.floor
        if self.ceiling is not None:
            out = out + self.lam_hi * torch.relu(health - self.ceiling) / self.ceiling
        return out


class Boredom:
    """A1+bored: raise the dose while the short-run information gain is below its long-run average."""

    def __init__(self, short: float = 0.1, long: float = 0.01, step: float = 0.05, lam_max: float = 1.5):
        self.short = self.long = None
        self.a_s, self.a_l, self.step, self.lam_max = short, long, step, lam_max
        self.extra = 0.0

    def update(self, gain: float) -> float:
        self.short = gain if self.short is None else (1 - self.a_s) * self.short + self.a_s * gain
        self.long = gain if self.long is None else (1 - self.a_l) * self.long + self.a_l * gain
        self.extra = min(self.lam_max, max(0.0, self.extra + (self.step if self.short < self.long else -self.step)))
        return self.extra


# --- where the turns are in a rendered conversation -------------------------------------------

def turn_positions(ids: list[int], tok, prefill: str = "<think>\n\n</think>\n\n<|action_start|") -> list[dict]:
    """For each (user, assistant) pair: 'state' = index of the user turn's last
    token (<|im_end|>), 'action' = indices of the sampled action tokens (after
    the fixed prefill, up to the assistant's <|im_end|>)."""
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    starts = [i for i, t in enumerate(ids) if t == im_start]
    turns, state = [], None
    for si, s in enumerate(starts):
        role = tok.decode(ids[s + 1:s + 2]).strip()
        end = next(j for j in range(s + 1, len(ids)) if ids[j] == im_end) if im_end in ids[s + 1:] else len(ids)
        if role == "user":
            state = end
        elif role == "assistant" and state is not None:
            body = ids[s + 1:end]
            first = None
            for j in range(1, len(body) + 1):
                if tok.decode(body[:j]).endswith(prefill):
                    first = j
                    break
            if first is not None:
                turns.append({"state": state, "action": list(range(s + 1 + first, end))})
            state = None
    return turns
