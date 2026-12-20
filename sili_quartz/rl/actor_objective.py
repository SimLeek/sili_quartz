"""Track A objective parts. The predictive-information machinery (gaussian_bc, pointwise_mi,
PredictiveInfo) and the superseded global tethers (InputTether, ChunkTether) lost the
tournament and live in sili_quartz/history/ (still importable for old arms). The text
below describes the original A.10 design.

Track A objective parts (A.10): predictive information of the agent's own stream,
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


import numpy as np
import math

import torch
from torch import Tensor, nn

from sili_quartz.energy.energy_hooks import mean_abs_outputs
from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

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


def calibrate_site(r10: float, r50: float, r90: float) -> tuple[float, float]:
    """(drive_mult, decay_div) for one energy site from its neurons' mean activity over the site mean
    (10th, 50th, 90th percentiles). A neuron of ratio r settles at energy e = div (1 - r / m):
    - m = r50 div / (div - 1) puts the median neuron on the setpoint (e = 1);
    - with rho = r / r50, div = min((2 - rho10) / (1 - rho10), (2 + rho90) / (rho90 - 1)) is the
      narrowest band that still keeps the 10th..90th percentile neurons inside the fire and shut-off
      limits (-2 < e < 2). Both bounds are > 1 for any spread, so div > 1 and m > 0.
    A site with no spread on one side (rho10 = 1 or rho90 = 1) takes its bound from the other side."""
    assert r50 > 0, "a site with a silent median neuron cannot be centred"
    lo, hi = r10 / r50, r90 / r50
    bounds = []
    if lo < 1:
        bounds.append((2 - lo) / (1 - lo))
    if hi > 1:
        bounds.append((2 + hi) / (hi - 1))
    div = min(bounds) if bounds else DECAY_DIV
    return r50 * div / (div - 1), div


def apply_calibration(energy, cal: dict) -> None:
    """Set each site's drive_mult / decay_div / cost_mult from an energy_calibrate.py file (its sites in
    make_energy's order: MLP per layer, attention per layer, then the input sites). Call before set_dose."""
    sites = cal["sites"]
    assert len(sites) == len(energy.sites) - (1 if getattr(energy, "out_index", None) is not None else 0), \
        f"calibration has {len(sites)} sites, energy has {len(energy.sites)}"
    for site, c in zip(energy.sites, sites):
        site.drive_mult = float(c["drive_mult"])
        site.decay_div = float(c["decay_div"])
        site.cost_mult = float(c.get("cost_mult", 1.0))


def apply_rates(energy, rates, floor: float, ceiling: float, quantiles: bool = False) -> dict:
    """Per-neuron setpoints (ScanSite.rate) from energy_calibrate.py --rates-out: each neuron's own mean
    activity over its site mean, clipped to [floor, ceiling] (a dead neuron is still woken up to the
    floor, a runaway one held to the ceiling). Every neuron at its own rate then sits on the setpoint:
    drive_mult = div / (div - 1) (calibrate_site with r50 = 1); decay_div keeps the site's band, so a
    neuron is still exhausted when it runs above its own rate by (div + 2) / (div - 1).

    No duty-cycle cap: the base model is dense (median neuron above 0.1x its site mean on 94-98% of
    tokens, 2026-12-16 calibration), so a cap on how often a neuron is on would exhaust every neuron.
    rates: the file's {"rate": [...], ...} or a bare list. quantiles=True: floor and ceiling are quantile
    levels of each site's own rates (e.g. 0.001 and 0.999: no neuron of the healthy base model is clipped,
    each site keeps its own range; a chosen level, not a derived one). Call after apply_calibration, before
    set_dose. Returns the share of each site's neurons clipped."""
    if quantiles:
        assert 0.0 <= floor < ceiling <= 1.0, f"rate quantiles must satisfy 0 <= floor < ceiling <= 1 ({floor}, {ceiling})"
    else:
        assert 0.0 < floor < ceiling < float("inf"), \
            f"rate floor and ceiling must satisfy 0 < floor < ceiling < inf (got {floor}, {ceiling}): a setpoint " \
            "of 0 would let a neuron stay off, an infinite one let it stay on"
    rates = rates["rate"] if isinstance(rates, dict) else rates
    assert len(rates) == len(energy.sites) - (1 if getattr(energy, "out_index", None) is not None else 0), \
        f"{len(rates)} rate vectors, energy has {len(energy.sites)} sites"
    clipped = {}
    for i, (site, r) in enumerate(zip(energy.sites, rates)):
        r = r.float()
        assert bool(torch.isfinite(r).all()), f"site {i}: non-finite rates"
        lo, hi = (float(torch.quantile(r, floor)), float(torch.quantile(r, ceiling))) if quantiles else (floor, ceiling)
        assert 0.0 < lo < hi < float("inf"), \
            f"site {i}: rate floor {lo} and ceiling {hi} must satisfy 0 < floor < ceiling < inf (0 = a neuron may stay off)"
        clipped[i] = round(float(((r < lo) | (r > hi)).float().mean()), 5)
        site.rate = r.clamp(lo, hi)
        div = site.decay_div if site.decay_div is not None else energy.decay_div
        site.drive_mult = div / (div - 1)
    return clipped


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
                 d_model: int = 1024, seed: int = 0, model: nn.Module | None = None, norm: str = "bank",
                 scale_calls: int = 1):
        """col_size > 1: neural columns across width too. Each group of col_size neurons
        (averaged over the chunk's layers) carries one value: the input reduced to
        d_model / col_size values by a fixed random orthogonal projection (not trained),
        so single neurons stay free and only each group's average is tied to the input.
        scale_calls (norm "none"): copy's error, the loss's unit, is pooled over the tokens of the last
        scale_calls scored calls. 1 for a window (all its transitions are scored in one call); the
        per-turn learner scores one transition per call and passes the window's transition count, so a
        still screen (copy error 0) is not divided by ~0."""
        super().__init__()
        assert n_layers % chunk == 0 and weight in ("uniform", "change")
        self.chunk, self.bank_size, self.weight, self.floor, self.top = chunk, bank, weight, floor, top
        self.n_chunks = n_layers // chunk if n_tethered is None else min(n_tethered, n_layers // chunk)
        assert norm in ("bank", "none")
        self.norm = norm  # "none": raw vectors compared as they are, loss relative to copy's error
        self.scale_calls = scale_calls
        # per chunk, the last scale_calls calls' (copy error sum, token count)
        self.scale_hist: list[list[tuple[float, int]]] = [[] for _ in range(self.n_chunks)]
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
        self.reset()

    def reset(self) -> None:
        """Clear the online cache (step / step_slots): the next frame is a first frame."""
        self.prev_pred: list[Tensor] | None = None  # step: frame t's column per chunk, graph kept for the backward
        self.prev_copy: list[Tensor] | None = None  # frame t's chunk input per chunk (the copy baseline)
        self.prev_shape = None  # what frame t + 1 must match to be scored (token count, slot grid)

    def _keep(self, i: int):
        def hook(_module, args):
            if self.units is not None and i < self.n_chunks * self.chunk:
                self.units[i] = args[0]
        return hook

    @staticmethod
    def _z(x: Tensor, ref: Tensor) -> Tensor:
        return (x - ref.mean(0)) / (ref.std(0) + 1e-5)

    def _column(self, hidden_states, lo: int, idx: Tensor) -> Tensor:
        """The column at positions idx: the chunk's layer outputs (or MLP units) averaged, with graph."""
        if self.units is not None:
            return torch.stack([self.units[lo + j][0, idx] for j in range(self.chunk)]).mean(0).float()
        return torch.stack([hidden_states[lo + j + 1][0, idx] for j in range(self.chunk)]).mean(0).float()

    def _score(self, c: int, pred: Tensor, target: Tensor, copy: Tensor):
        """Chunk c's loss for predictions pred (rows, d) against target (detached), with copy (detached) as
        the baseline; updates chunk c's banks. Returns (loss, per-row error, per-row copy error, raw copy
        error or None)."""
        if self.reduce is not None:
            pred = pred.reshape(pred.shape[0], -1, self.col_size).mean(-1)  # each width column's average
            target, copy = target @ self.reduce, copy @ self.reduce
        ref_x = pred.detach() if self.bx[c] is None else torch.cat([self.bx[c], pred.detach()], 0)
        ref_y = target if self.by[c] is None else torch.cat([self.by[c], target], 0)
        raw = None
        # norm "none" (the design, what runs): plain averages compared with the input as they are.
        # norm "bank" (inherited from ChunkTether): each side z-scored per dimension by its own bank
        # of recent values; it rescaled the column's copy-like part and did not learn per token
        if self.norm == "none":
            err = (pred - target).pow(2).mean(1)
            copy_err = (copy - target).pow(2).mean(1)
            hist = (self.scale_hist[c] + [(float(copy_err.sum()), copy_err.numel())])[-self.scale_calls:]
            self.scale_hist[c] = hist
            # so 1.0 = as good as copy, per chunk
            scale = sum(e for e, _ in hist) / sum(k for _, k in hist) + 1e-9
            raw = round(float(copy_err.mean()), 4)  # copy's own error in raw units: shows input drift
            err, copy_err = err / scale, copy_err / scale
        else:
            target_z, copy_z = self._z(target, ref_y), self._z(copy, ref_y)
            err = (self._z(pred, ref_x) - target_z).pow(2).mean(1)  # per token
            copy_err = (copy_z - target_z).pow(2).mean(1)
        if self.weight == "change":
            w = copy_err / (copy_err.mean() + 1e-9) + self.floor
            loss = (w * err).sum() / w.sum()
        else:
            loss = err.mean()
        self.bx[c] = ref_x[-self.bank_size:]
        self.by[c] = ref_y[-self.bank_size:].detach()
        return loss, err, copy_err, raw

    def _report(self, scored: list, n_tok: int) -> dict:
        losses, errs, copies, top_errs, top_copies, raw_copy = [], [], [], [], [], []
        for loss, err, copy_err, raw in scored:
            top = copy_err.topk(max(1, int(self.top * copy_err.numel()))).indices
            losses.append(loss)
            err, copy_err = err.detach(), copy_err.detach()
            errs.append(round(float(err.mean()), 4))
            copies.append(round(float(copy_err.mean()), 4))
            top_errs.append(round(float(err[top].mean()), 4))
            top_copies.append(round(float(copy_err[top].mean()), 4))
            if raw is not None:
                raw_copy.append(raw)
        return {"tether_loss": torch.stack(losses).mean(), "tether_mse": float(np.mean(errs)),
                "tether_copy_mse": float(np.mean(copies)), "tether_chunk_mse": errs,
                "tether_chunk_copy_mse": copies, "tether_top_mse": top_errs, "tether_top_copy_mse": top_copies,
                "tether_tokens": n_tok, **({"tether_raw_copy_mse": raw_copy} if raw_copy else {})}

    def _online(self, hidden_states, targets: list[Tensor], shape, preds: list[Tensor],
                copies: list[Tensor]) -> dict | None:
        """Score the cached frame against this frame's targets (if it matches), then cache this frame."""
        out = None
        if self.prev_pred is not None and self.prev_shape == shape:
            scored = [self._score(c, self.prev_pred[c], targets[c], self.prev_copy[c]) for c in range(self.n_chunks)]
            out = self._report(scored, int(targets[0].shape[0]))
            out["pair_skill"] = float(scored[0][2].detach().mean() - scored[0][1].detach().mean())
        self.prev_pred, self.prev_copy, self.prev_shape = preds, copies, shape
        return out

    def step(self, hidden_states, image_idx: Tensor) -> dict | None:
        """ONLINE: one frame per call, one backward per pair. hidden_states: this frame's forward alone
        (hidden_states[i] = layer i's input, (1, L, d)), image_idx: its image tokens' positions. Scores the
        previous frame's cached column against this frame's chunk input at the same patches, then caches
        this frame's column. Returns None on a first frame or a resolution change; else the loss dict,
        whose tether_loss holds the previous frame's graph: backward it before the next forward changes
        the weights. Frame t's column cannot see action t (it comes after the patches): step_slots can."""
        targets = [hidden_states[c * self.chunk][0, image_idx].detach().float() for c in range(self.n_chunks)]
        preds = [self._column(hidden_states, c * self.chunk, image_idx) for c in range(self.n_chunks)]
        return self._online(hidden_states, targets, int(image_idx.numel()), preds, targets)

    def step_slots(self, hidden_states, slot_idx: Tensor, image_idx: Tensor, grid, pool: int = 1) -> dict | None:
        """ONLINE, action-aware (streaming/query_slots.py). In the stream a turn opens with the query slots
        for the previous frame (after the previous action), then its own frame: the column at the slots
        predicts this frame, so the pair is inside one turn and its loss is returned now (no graph kept
        across calls). Target: this frame's chunk input pooled over the slots' pool x pool cells (detached);
        copy: the previous frame's, kept from the previous call. Returns None on a first frame or a grid
        change. grid: this frame's image_grid_thw row."""
        from sili_quartz.streaming.query_slots import merged_grid, pool_cells

        g = merged_grid(grid)
        targets = [pool_cells(hidden_states[c * self.chunk][0, image_idx], *g, pool).detach().float()
                   for c in range(self.n_chunks)]
        out = None
        shape = ("slots", g)  # the copy is valid for a frame of the same grid
        if self.prev_copy is not None and self.prev_shape == shape and slot_idx.numel():
            preds = [self._column(hidden_states, c * self.chunk, slot_idx) for c in range(self.n_chunks)]
            scored = [self._score(c, preds[c], targets[c], self.prev_copy[c]) for c in range(self.n_chunks)]
            out = self._report(scored, int(slot_idx.numel()))
            out["pair_skill"] = float(scored[0][2].detach().mean() - scored[0][1].detach().mean())
        self.prev_pred, self.prev_copy, self.prev_shape = None, targets, shape
        return out

    def forward(self, hidden_states, runs: list[tuple[int, int]], slots: list[tuple[int, int]] | None = None,
                grids: list | None = None, pool: int = 1) -> dict | None:
        """OFFLINE: trains on a stored, replayed window, where frame t+1 is already in the
        sequence. The online version is step / step_slots (one frame per call, the column kept
        until the next frame arrives).

        hidden_states: hidden states as the model returns them (hidden_states[i] = layer i's input, (1, L, d)).
        runs: (start, end) token positions of each turn's image tokens, in turn order.
        slots (action-aware, streaming/query_slots.py): (start, end) of each query-slot block; the
        block after action t (before frame t+1) is read instead of frame t's patches, against
        frame t+1's input pooled over the same pool x pool cells (grids: each image's image_grid_thw row).
        Frame t's patches come before action t, so without slots the column cannot see the action."""
        if slots:
            from sili_quartz.streaming.query_slots import merged_grid, pool_cells

            # each slot block between image runs i and i + 1 predicts run i + 1
            pairs = []
            for a, b in slots:
                i = max((j for j, (_, e) in enumerate(runs) if e <= a), default=None)
                if i is None or i + 1 >= len(runs) or not runs[i + 1][0] >= b:
                    continue
                if runs[i][1] - runs[i][0] != runs[i + 1][1] - runs[i + 1][0]:
                    continue
                pairs.append(((a, b), runs[i], runs[i + 1], merged_grid(grids[i]), merged_grid(grids[i + 1])))
            pairs = [p for p in pairs if p[3] == p[4]]
            if not pairs:
                return None
            pair_turn = [runs.index(p[1]) for p in pairs]  # each pair predicts this turn's next frame
            pair_n = [p[0][1] - p[0][0] for p in pairs]
            dev = hidden_states[0].device
            x_idx = torch.cat([torch.arange(a, b) for (a, b), *_ in pairs]).to(dev)

            def pooled(h, which):  # frame t (1) or t + 1 (2) of every pair, pooled to the slot cells
                return torch.cat([pool_cells(h[0, p[which][0]:p[which][1]], *p[3], pool) for p in pairs])

            def xyc(lo):
                return (self._column(hidden_states, lo, x_idx), pooled(hidden_states[lo], 2).detach().float(),
                        pooled(hidden_states[lo], 1).detach().float())

            n_tok = int(x_idx.numel())
        else:
            # consecutive frames (t, t+1) with the same number of image tokens (same resolution)
            keep_i = [i for i in range(len(runs) - 1) if runs[i][1] - runs[i][0] == runs[i + 1][1] - runs[i + 1][0]]
            pairs = [(runs[i], runs[i + 1]) for i in keep_i]
            if not pairs:
                return None
            pair_turn, pair_n = keep_i, [b - a for (a, b), _ in pairs]
            # every frame-t image token position, all pairs concatenated: (pairs * tokens per frame,)
            cur_idx = torch.cat([torch.arange(a, b) for (a, b), _ in pairs]).to(hidden_states[0].device)
            # the same patch's position in frame t+1, aligned element by element with cur_idx
            nxt_idx = torch.cat([torch.arange(a, b) for _, (a, b) in pairs]).to(hidden_states[0].device)

            def xyc(lo):
                # the column at frame t's patches; the target: the chunk's input at the same patch on frame
                # t+1, detached; copy, the baseline: the chunk's input at the patch on frame t
                return (self._column(hidden_states, lo, cur_idx), hidden_states[lo][0, nxt_idx].detach().float(),
                        hidden_states[lo][0, cur_idx].detach().float())

            n_tok = int(cur_idx.numel())
        scored = []
        for c in range(self.n_chunks):
            x, y, cur = xyc(c * self.chunk)
            scored.append(self._score(c, x, y, cur))
        out = self._report(scored, n_tok)
        # each turn's prediction skill on its transition (copy error minus the column's, in units of the
        # window's mean copy error): 0 on a still screen, > 0 when the change was predicted
        _, err0, copy0, _ = scored[0]
        out["pair_skill"] = {t: float(cp.mean() - sp.mean()) for t, sp, cp in
                             zip(pair_turn, err0.detach().split(pair_n), copy0.detach().split(pair_n))}
        return out


class OutputTether(nn.Module):
    """UNPROVEN: could be useful, not shown to help in any run yet; keep or move to history
    once tested. The output side of the depth columns. The output neurons decide the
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


def layer_group_bounds(n_layers: int, groups: int) -> list[int]:
    """Contiguous near-equal groups covering every layer: group g is layers bounds[g] .. bounds[g + 1] - 1.
    (n_layers // groups per group dropped the top n_layers % groups layers; equal when it divides.)"""
    assert 1 <= groups <= n_layers
    return [round(g * n_layers / groups) for g in range(groups + 1)]


class SelfPredictor(nn.Module):
    """A predictor of the model's own next state, for learning progress as a reward (--reward progress).

    State of a turn: the hidden state at the user turn's end, averaged within each of `groups` layer groups,
    each projected to `dim` by a fixed random projection and scaled to unit RMS. A linear map predicts the
    next turn's state from this one, trained on its own (inputs detached: it never changes the model) by
    mean squared error. `step` returns the error before the update; its fall over time is the learning
    progress (bend_proofs/learning_progress: 0 for a dark room and for noise, paid once per new learnable
    structure, and it telescopes so it cannot be farmed)."""

    def __init__(self, d_model: int, n_layers: int, groups: int = 8, dim: int = 64, lr: float = 1e-3,
                 seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(d_model, dim, generator=g) / dim ** 0.5)
        self.groups = groups
        self.bounds = layer_group_bounds(n_layers, groups)
        self.lin = nn.Linear(groups * dim, groups * dim)
        self.opt = torch.optim.Adam(self.lin.parameters(), lr=lr)

    @torch.no_grad()
    def state(self, hs, pos: int) -> Tensor:
        b = self.bounds
        x = torch.stack([torch.stack([hs[1 + l][0, pos] for l in range(b[g], b[g + 1])]).float().mean(0)
                         for g in range(self.groups)]) @ self.proj
        x = x.flatten()
        return x / (x.pow(2).mean().sqrt() + 1e-6)

    def step(self, hs_a, pos_a: int, hs_b, pos_b: int) -> float:
        xa, xb = self.state(hs_a, pos_a), self.state(hs_b, pos_b)
        loss = (self.lin(xa) - xb).pow(2).mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return float(loss.detach())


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
            z = self.standardize(name, r)
            for k in keys:
                out[k] += z[k]
        return out

    def standardize(self, name: str, r: dict[int, float]) -> dict[int, float]:
        """One drive's rewards against its running mean and standard deviation (updated with them first)."""
        st = self.stats.setdefault(name, [0, 0.0, 0.0])
        for v in r.values():
            st[0] += 1
            d = v - st[1]
            st[1] += d / st[0]
            st[2] += d * (v - st[1])
        sd = (st[2] / st[0]) ** 0.5 if st[0] > 1 else 1.0
        return {k: (v - st[1]) / sd if sd > 0 else 0.0 for k, v in r.items()}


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
