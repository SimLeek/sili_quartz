"""A small zero- or random-init agent for pixel worlds: the column encoder, a Qwen3.5-style hybrid decoder, a
policy head over discrete actions, an action-aware next-input predictor, and the intrinsic rewards and
energy of the Minecraft setup kept at the end of PR #8 (ENL33FN / EFX_ctl).

Per decision t of world b (one stream per world):

    frames f_{t-1}, f_t --column encoder--> 16 merged tokens z_t (192 each)
    decoder tokens: [previous action a_{t-1}] [z_t projected, 16 tokens] [decision query]
    decision query's final hidden h_t -> policy logits (17 actions), critic value
    predictor P(h_t, a) -> the next frame f_{t+1} pooled per merged token (4 x 4 x RGB per 16 x 16 region)

Encoder (examples/video_column_pretrain.py's defaults, docs/results/2026-12-22-merged-token-information.md):
block columns + input member, uniform loss, energy target "predict" with energy's gradient outside Adam
(plain SGD 3e-3), pixels in [0, 1], lr 3e-4; the merger trained by JEPA + VICReg on the merged tokens of
consecutive windows (predictor z_t -> z_{t+1}, variance and covariance terms; 25 / 25 / 1), its input
detached so the blocks train on the columns alone (as merger_pretrain.py's frozen blocks). The decoder reads
the merged tokens detached (the encoder trains itself; the downstream gradient's weight beta = 0).

Decoder and rewards (examples/gamescaling_trainer.py's defaults, the ENL33FN setup):
- loss = PPO clipped surrogate on the sampled actions (ratio to the acting log-prob, eps 0.2) + the health
  dual on the middle layer's participation ratio + the next-input predictor's squared error (into the
  decoder) + energy's setpoint, wake and KL gradients injected at every decoder weight's input (dose 0.33);
- reward per action, each drive standardized by its running statistics and summed (RewardMix): energy (the
  reduction of the decoder's energy neurons' mean setpoint distance over the frame's tokens, middle layers
  weighted), episodic (novelty of the next state against the world's rolling memory, k = 10), progress (the
  learning progress of a predictor of the decoder's own next state, ProgressMeter window 10), noop_dev (the
  effect reward: 0.5 sum (T - P(h, NOOP))^2 / v over the next frame's cells, v the predictor's running
  per-cell residual variance; the counterfactual is the predictor's, no second world step);
- the critic: WarmCritic (gamma 0.9), steering by its explained variance;
- actor energy: the decoder's energy at dose 1 x (wake_base 0.002 + frustration level), per world;
  frustration (the advantage's 10-decision average below -0.69 while beta > 0.5) starts extinction bursts
  (FrustrationBursts) that raise that world's dose and drive Twitch over the action columns (10 / min, 6 s
  hold, a decision = DECISION_S seconds of its clock).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sili_quartz.agent.hybrid import Carry, HybridDecoder, hybrid_config
from sili_quartz.energy.energy_scan import DENSITY_RANGE, ScanEnergy, ScanSite
from sili_quartz.vision.column_encoder import ColumnEncoder, EncoderSpec, lecun_init_, patch_targets, zero_init_

DECISION_S = 0.2  # seconds of the twitch / frustration clocks per decision (the online-run goal, ~0.2 s)


@dataclass
class AgentSpec:
    width: int = 256
    layers: int = 4
    heads: int = 4
    kv_heads: int = 2
    mlp: int = 768
    full_every: int = 4  # Qwen3.5's 3 Gated DeltaNet : 1 full attention
    n_actions: int = 17
    noop: int = 0


def variance_term(z: Tensor) -> Tensor:
    """VICReg's variance term: hinge on each dimension's standard deviation below 1."""
    return F.relu(1.0 - (z.var(0) + 1e-4).sqrt()).mean()


def covariance_term(z: Tensor) -> Tensor:
    """VICReg's covariance term: squared off-diagonal covariances over the dimension count."""
    z = z - z.mean(0)
    c = (z.T @ z) / (len(z) - 1)
    return (c - torch.diag(torch.diag(c))).pow(2).sum() / z.shape[1]


def participation_ratio_np(z: Tensor) -> float:
    """Effective number of dimensions (sum lambda)^2 / sum lambda^2 of z's (rows, dims) covariance."""
    ev = torch.linalg.eigvalsh(torch.cov(z.T.double())).clamp_min(0)
    return float(ev.sum() ** 2 / (ev.pow(2).sum() + 1e-30))


def activation_mean_silu() -> float:
    """E|silu(z)|, z ~ N(0, 1): the decoder MLP activation's mean at a unit-variance operating point."""
    z = torch.linspace(-12, 12, 200_001, dtype=torch.float64)
    w = torch.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return float((F.silu(z).abs() * w).sum() * (z[1] - z[0]))


def decoder_energy(dec: HybridDecoder, dose: float = 0.33, rate_tau: float = 1e3,
                   extra: list[tuple[nn.Module, str, int]] = ()) -> ScanEnergy:
    """ScanEnergy at every decoder site of HybridDecoder.energy_sites() (each weight's input), no reference
    model: site mean = E|x| at a unit-variance operating point for its kind, self-set setpoints ("mixed", tau
    1e3 tokens, bounds [0.1, 10]), KL density at DENSITY_RANGE's ceiling, per world (batch row) and token.
    Each ScanSite carries .layer (its decoder layer) and .kind. extra: more (module, kind, layer) sites, e.g. the
    C-TeC heads' outputs (kind "head")."""
    silu, gauss = activation_mean_silu(), math.sqrt(2 / math.pi)
    means = {"norm": gauss, "linear": gauss, "silu": silu, "gated": silu * gauss, "head": gauss}
    sites = []
    for module, kind, layer in [*dec.energy_sites(), *extra]:
        s = ScanSite(module, mean=means[kind], density=DENSITY_RANGE[1])
        s.layer, s.kind = layer, kind
        sites.append(s)
    energy = ScanEnergy(sites)
    for s in sites:
        s.drive_mult = energy.decay_div / (energy.decay_div - 1)
        s.rate_tau, s.rate_floor, s.rate_ceiling, s.rate_source = rate_tau, 0.1, 10.0, "mixed"
    energy.set_dose(cost_scale=dose, noise_scale=dose)
    energy.wake_resample, energy.wake_per_token = True, True
    return energy


class StatePredictor(nn.Module):
    """actor_objective.SelfPredictor over many transitions at once: a decision's state is each decoder layer's
    output at the decision query (one group per layer), each projected to `dim` by a fixed random matrix and
    scaled to unit RMS; a linear map predicts the next decision's state, trained on its own (inputs detached).
    step() returns each transition's error before the update; its fall is the learning progress."""

    def __init__(self, width: int, layers: int, dim: int = 64, lr: float = 1e-3, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(width, dim, generator=g) / dim ** 0.5)
        self.lin = nn.Linear(layers * dim, layers * dim)
        self.opt = torch.optim.Adam(self.lin.parameters(), lr=lr)

    @torch.no_grad()
    def state(self, q_layers: Tensor) -> Tensor:
        """(layers, N, width) -> (N, layers * dim)."""
        x = (q_layers.float() @ self.proj).permute(1, 0, 2).flatten(1)
        return x / (x.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)

    def step(self, qa: Tensor, qb: Tensor) -> Tensor:
        xa, xb = self.state(qa), self.state(qb)
        err = (self.lin(xa) - xb).pow(2).mean(-1)
        self.opt.zero_grad(set_to_none=True)
        err.mean().backward()
        self.opt.step()
        return err.detach()


class CtecHeads(nn.Module):
    """C-TeC's critic as heads on the decoder's columns (examples/craftax_agent.py --reward ctec,...): phi = a
    linear map of [the decision query's depth-averaged column, the action's embedding], psi = a linear map of a
    decision's depth-averaged frame column, both unit vectors; a learned temperature. At zero init, the energy
    sites on their outputs (Agent) give the distances a nonzero start."""

    def __init__(self, width: int, init: str, dim: int = 64):
        super().__init__()
        self.phi, self.psi = nn.Linear(2 * width, dim), nn.Linear(width, dim)
        self.log_temp = nn.Parameter(torch.zeros(()))
        for m in (self.phi, self.psi):
            zero_init_(m) if init == "zero" else lecun_init_(m)

    def encode(self, col_q: Tensor, a_emb: Tensor, col_f: Tensor) -> tuple[Tensor, Tensor]:
        p = F.normalize(self.phi(torch.cat([col_q, a_emb], -1)).float(), dim=-1)
        return p, F.normalize(self.psi(col_f).float(), dim=-1)


class Agent(nn.Module):
    def __init__(self, enc_spec: EncoderSpec, spec: AgentSpec, init: str, seed: int = 0, old_gpu: bool = True,
                 ctec: bool = False):
        super().__init__()
        self.enc_spec, self.spec, self.init = enc_spec, spec, init
        self.encoder = ColumnEncoder(enc_spec, init, seed, energy=True, dose=0.33, energy_target="predict",
                                     attention="one_call" if old_gpu else "per_image",
                                     patch_embed="linear" if old_gpu else "conv")
        # the merger reads the blocks detached: JEPA + VICReg trains it, the columns train the blocks
        self.encoder.model.merger.register_forward_pre_hook(lambda _m, args: (args[0].detach(), *args[1:]))
        out, w = enc_spec.out, spec.width
        self.tokens = (enc_spec.grid // enc_spec.merge) ** 2  # merged tokens per frame
        self.values = enc_spec.values  # predicted values per merged token (3 x out_px^2)
        self.jepa = nn.Sequential(nn.Linear(out, 2 * out), nn.GELU(), nn.Linear(2 * out, out))
        self.inp = nn.Linear(out, w)
        self.act_emb = nn.Embedding(spec.n_actions + 1, w)  # + "no previous action" at a stream's start
        self.query = nn.Parameter(torch.zeros(w))
        self.decoder = HybridDecoder(hybrid_config(w, spec.layers, spec.heads, spec.kv_heads, spec.mlp,
                                                   spec.full_every), init, seed)
        self.policy = nn.Linear(w, spec.n_actions)
        self.predict = nn.Sequential(nn.Linear(2 * w, 2 * w), nn.SiLU(), nn.Linear(2 * w, self.tokens * self.values))
        torch.manual_seed(seed + 1)
        for m in (self.jepa, self.inp, self.policy, self.predict):
            zero_init_(m) if init == "zero" else lecun_init_(m)
        with torch.no_grad():
            if init == "random":
                self.act_emb.weight.normal_(0.0, 1.0)
                self.query.normal_(0.0, 1.0)
            else:
                self.act_emb.weight.zero_()
        # C-TeC's critic as heads on the columns (the ctec drive); energy sites on their outputs: at zero init
        # phi = psi = 0 makes every distance 0, where a distance has no gradient
        self.ctec = CtecHeads(w, init) if ctec else None
        extra = [(self.ctec.phi, "head", spec.layers - 1), (self.ctec.psi, "head", spec.layers - 1)] if ctec else []
        self.energy = decoder_energy(self.decoder, extra=extra)
        self.per_decision = 1 + self.tokens + 1

    # --- encoder ----------------------------------------------------------------------------------------

    @torch.no_grad()
    def encode_now(self, prev: Tensor, cur: Tensor) -> Tensor:
        """Acting: the merged tokens of the window (prev, cur), (B, 3, H, W) each in [0, 1] -> (B, tokens, out).
        Encoder energy off (it trains on the learner's segment forward)."""
        e = self.encoder.energy
        was = e.enabled
        e.enabled = False
        try:
            z, _ = self.encoder(torch.stack([prev, cur], 1))
        finally:
            e.enabled = was
        return z.reshape(prev.shape[0], self.tokens, -1)

    def encoder_losses(self, clips: Tensor) -> tuple[Tensor, Tensor, dict]:
        """clips (B, L, 3, H, W) in [0, 1]: the block columns' next-frame loss (the merger column left out: the
        merger trains on JEPA + VICReg) and the merger's JEPA + VICReg loss. Returns (column loss, merger loss,
        stats)."""
        s = self.enc_spec
        b, l = clips.shape[:2]
        windows = l - s.temporal + 1
        z, cols = self.encoder(clips)
        nxt = clips[:, s.temporal:].reshape(-1, 3, s.frame, s.frame)            # frames t + 1
        cur = clips[:, s.temporal - 1:l - 1].reshape(-1, 3, s.frame, s.frame)   # frames t (copy)
        n_used, col_loss, stats = windows - 1, 0.0, {}
        blocks = list(zip(cols[:-1], self.encoder.regions[:-1]))
        for i, (col, region) in enumerate(blocks):
            per_win = col.shape[0] // (b * windows)
            pred = col.reshape(b, windows, per_win, -1)[:, :n_used].reshape(-1, s.values)
            tgt, cp = patch_targets(nxt, s, region), patch_targets(cur, s, region)
            err, copy_err = (pred - tgt).pow(2).mean(-1), (cp - tgt).pow(2).mean(-1)
            col_loss = col_loss + err.mean()
            stats[f"col{i}_vs_copy"] = float(err.mean().detach() / (copy_err.mean() + 1e-8))
        col_loss = col_loss / len(blocks)
        zz = z.reshape(b, windows, self.tokens, -1)
        zf = zz.reshape(-1, zz.shape[-1])
        pred_l = F.mse_loss(self.jepa(zz[:, :-1].reshape(-1, zz.shape[-1])), zz[:, 1:].reshape(-1, zz.shape[-1]))
        var_l, cov_l = variance_term(zf), covariance_term(zf)
        stats.update({"jepa_pred": float(pred_l.detach()), "jepa_var": float(var_l.detach()),
                      "jepa_cov": float(cov_l.detach())})
        return col_loss, 25 * pred_l + 25 * var_l + cov_l, stats

    # --- decoder ----------------------------------------------------------------------------------------

    def decoder_input(self, z: Tensor, prev_actions: Tensor) -> Tensor:
        """z (B, T, tokens, out) merged tokens, prev_actions (B, T) the action before each decision (n_actions
        = none) -> (B, T * per_decision, width)."""
        b, t = prev_actions.shape
        a = self.act_emb(prev_actions)[:, :, None]
        x = self.inp(z)
        q = self.query.expand(b, t, 1, -1)
        return torch.cat([a, x, q], 2).reshape(b, t * self.per_decision, -1)

    def run(self, z: Tensor, prev_actions: Tensor, carry: Carry | None) -> dict:
        """The decoder over a segment's first T decisions from the carried state. Returns h (B, T, width) at
        the decision queries, logits (B, T, actions), the per-layer outputs at the queries (layers, B, T, w),
        the frame tokens' per-layer means (layers, B, T, w), the carry after, and the middle layer's outputs."""
        x = self.decoder_input(z, prev_actions)
        hid, outs, c = self.decoder(x, carry)
        b, t = prev_actions.shape
        hid = hid.reshape(b, t, self.per_decision, -1)
        h = hid[:, :, -1]
        q_layers = torch.stack([o.reshape(b, t, self.per_decision, -1)[:, :, -1] for o in outs])
        frame_layers = torch.stack([o.reshape(b, t, self.per_decision, -1)[:, :, 1:-1].mean(2) for o in outs])
        mid = outs[len(outs) // 2]
        return {"h": h, "logits": self.policy(h), "q_layers": q_layers, "frame_layers": frame_layers,
                "carry": c, "mid": mid}

    def predict_next(self, h: Tensor, actions: Tensor) -> Tensor:
        """(B, T, w), (B, T) -> the next frame's pooled cells (B, T, tokens, values)."""
        a = self.act_emb(actions)
        return self.predict(torch.cat([h, a], -1)).reshape(*h.shape[:-1], self.tokens, self.values)

    def next_targets(self, frames: Tensor) -> Tensor:
        """frames (B, T, 3, H, W) in [0, 1] -> each frame pooled per merged token (B, T, tokens, values), the
        merger region's out_px x out_px x RGB, in the encoder's token order."""
        s = self.enc_spec
        b, t = frames.shape[:2]
        return patch_targets(frames.reshape(b * t, 3, s.frame, s.frame), s, s.patch * s.merge).reshape(
            b, t, self.tokens, self.values)
