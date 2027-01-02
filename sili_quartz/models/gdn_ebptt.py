"""e-BPTT for the hybrid decoder's Gated DeltaNet layers (agent/hybrid.py): credit for the recurrent state that
crosses a detached segment boundary, without keeping the earlier segment's graph (models/ebptt.py does the
same for the Titans memory).

Qwen3.5's gated delta rule, per token and head (k L2-normalized, alpha = exp(g)):

    S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T          (S: d_k x d_v)

When the next segment starts from a detached S_0, the gradient G = dL/dS_0 has nowhere to go. With
v_t = W_v u_t and k_t = W_k u_t (u: the input of in_proj_qkv; the short convolution and SiLU between are not
modelled), the credit into the writes of the earlier segments is

    dL/dW_v = G^T E_V,   E_V <- alpha (I - beta k k^T) E_V + beta k u^T      (exact carry, d_k x d_in)
    dL/dW_k ~ G   E_K,   E_K <- alpha E_K + delta u^T,  delta = beta (v - (alpha S)^T k)   (d_v x d_in)

with k and v actually silu(depthwise causal conv(W u)): one trace per conv tap (u_{t - tau}), weighed in the
credit by each channel's tap weights (exact for the conv), times each channel's mean SiLU slope. The conv's own
carried state (W u of the last K inputs) is credited exactly; it dominates over a short next segment.

E_V keeps the state's own dynamics (Titans' e-BPTT measured that as required: a plain sum went to chance);
E_K keeps only the decay (approximate, as Titans' K side), scaled by 1 / |k before normalization|. The
traces are running sums over the whole stream: no earlier graph is kept. tests/test_gdn_ebptt.py measures the
credit against true backprop through the boundary.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch import Tensor


def gdn_layers(decoder) -> list[tuple[int, torch.nn.Module]]:
    return [(i, l.linear_attn) for i, l in enumerate(decoder.layers) if hasattr(l, "linear_attn")]


class GDNTraces:
    """E_V (B, H, d_k, d_in), E_K (B, H, d_v, d_in) and 1 / |k| per Gated DeltaNet layer, one row per world."""

    def __init__(self):
        self.ev: dict[int, Tensor] = {}  # (B, H, K, d_k, d_in): one trace per conv tap
        self.ek: dict[int, Tensor] = {}  # (B, H, K, d_v, d_in)
        self.utail: dict[int, Tensor] = {}  # (B, K - 1, d_in): the last inputs, for the taps across a boundary
        self.ulast: dict[int, Tensor] = {}  # (B, K, d_in): the inputs behind the carried conv state (K tokens)
        self.kscale: dict[int, float] = {}
        self.slope: dict[int, Tensor] = {}  # (C,) running mean SiLU slope per conv channel
        self.n_seen: dict[int, int] = {}

    def _map(self, f) -> "GDNTraces":
        t = GDNTraces()
        t.ev = {i: f(v) for i, v in self.ev.items()}
        t.ek = {i: f(v) for i, v in self.ek.items()}
        t.utail = {i: f(v) for i, v in self.utail.items()}
        t.ulast = {i: f(v) for i, v in self.ulast.items()}
        t.kscale, t.slope, t.n_seen = dict(self.kscale), {i: v.clone() for i, v in self.slope.items()}, dict(self.n_seen)
        return t

    def clone(self) -> "GDNTraces":
        return self._map(lambda v: v.clone())

    def select(self, rows: Tensor) -> "GDNTraces":
        return self._map(lambda v: v[rows])

    def to(self, device) -> "GDNTraces":
        t = self._map(lambda v: v.to(device))
        t.slope = {i: v.to(device) for i, v in self.slope.items()}
        return t


@contextlib.contextmanager
def record(decoder):
    """During the forwards inside: per Gated DeltaNet layer (index into decoder.layers), the in_proj_qkv input u
    (B, T, d_in) and the delta rule's key, value (B, T, H, d), g, beta (B, T, H), detached, joined over every
    call inside (a window fed in pieces, e.g. acting step by step), and the first call's initial state."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    recs: dict[int, dict] = {}
    current: list[int] = []
    hooks = []
    for i, la in gdn_layers(decoder):
        def pre(_mod, args, i=i):
            recs.setdefault(i, {"u": [], "key": [], "value": [], "g": [], "beta": []})["u"].append(args[0].detach())
            current.append(i)
        hooks.append(la.in_proj_qkv.register_forward_pre_hook(pre))
    names = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
    saved = {n: getattr(M, n) for n in names}

    def wrap(fn):
        def f(query, key, value, g=None, beta=None, initial_state=None, **kw):
            r = recs[current[-1]]
            for name, x in (("key", key), ("value", value), ("g", g), ("beta", beta)):
                r[name].append(x.detach())
            if "s0" not in r:
                r["s0"] = None if initial_state is None else initial_state.detach()
            return fn(query, key, value, g=g, beta=beta, initial_state=initial_state, **kw)
        inner = getattr(fn, "__wrapped__", None)
        if inner is not None:  # hybrid.torch_gated_delta swaps in __wrapped__ (plain torch) on the CPU
            f.__wrapped__ = wrap(inner)
        return f

    try:
        for n in names:
            setattr(M, n, wrap(saved[n]))
        yield recs
    finally:
        for n, f in saved.items():
            setattr(M, n, f)
        for h in hooks:
            h.remove()
        for r in recs.values():  # join the calls along time
            for name in ("u", "key", "value", "g", "beta"):
                if isinstance(r[name], list):
                    r[name] = torch.cat(r[name], 1)
        # wrap calls itself, so its closure cell holds it: a cycle through recs that only the cycle collector
        # frees (a 1024-frame window's recordings piled up for ~20 rollouts, up to 1.5 GiB, between collections)
        del wrap


@torch.no_grad()
def update_reference(traces: GDNTraces, recs: dict, decoder, start: int = 0) -> GDNTraces:
    """traces after the recorded writes from token `start` on (the tokens before it only advance the state: a
    window's prefix, already in the traces). Returns a new GDNTraces; `traces` is left as it is.

    The short convolution is kept exactly: one trace per tap (lag tau), fed u_{t - tau}; the credit weighs the
    taps by each channel's own conv weights. SiLU's slope enters as each channel's running mean (it varies per
    token, which would need a trace per channel)."""
    out = traces.clone()
    for i, r in recs.items():
        la = decoder.layers[i].linear_attn
        K = la.conv_kernel_size
        u = r["u"].float()  # (B, T, d_in)
        k_raw = r["key"].float()  # (B, T, H, d_k)
        k = F.normalize(k_raw, dim=-1, eps=1e-6)
        v, beta, alpha = r["value"].float(), r["beta"].float(), r["g"].float().exp()
        B, T, H, dk = k.shape
        dv, din = v.shape[-1], u.shape[-1]
        tail = out.utail.get(i, torch.zeros(B, K - 1, din, device=u.device))
        u_ext = torch.cat([tail, u], 1)  # u_ext[:, t + K - 1 - tau] = u_{t - tau}
        # the SiLU slope per channel: pre-activations recomputed from u (the conv over in_proj_qkv's output)
        x = u_ext @ la.in_proj_qkv.weight.float().T  # (B, T + K - 1, C)
        w = la.conv1d.weight.float()[:, 0]  # (C, K)
        pre = sum(w[:, K - 1 - tau] * x[:, K - 1 - tau:K - 1 - tau + T] for tau in range(K))
        sig = torch.sigmoid(pre)
        slope = (sig * (1 + pre * (1 - sig))).mean((0, 1))  # (C,)
        n_seen = out.n_seen.get(i, 0) + B * T
        old = out.slope.get(i, slope)
        out.slope[i] = old + (slope - old) * (B * T) / n_seen
        out.n_seen[i] = n_seen
        S = torch.zeros(B, H, dk, dv, device=u.device) if r["s0"] is None else r["s0"].float().clone()
        ev = out.ev.get(i, torch.zeros(B, H, K, dk, din, device=u.device))
        ek = out.ek.get(i, torch.zeros(B, H, K, dv, din, device=u.device))
        for t in range(T):
            a, bt, kt = alpha[:, t, :, None, None], beta[:, t, :, None], k[:, t]
            S = a * S
            delta = bt * (v[:, t] - torch.einsum("bhkv,bhk->bhv", S, kt))
            if t >= start:
                ut = torch.stack([u_ext[:, t + K - 1 - tau] for tau in range(K)], 1)  # (B, K, d_in)
                ev = a[..., None] * ev
                ev = ev - (bt[..., None, None] * kt[:, :, None, :, None]
                           * torch.einsum("bhk,bhtkd->bhtd", kt, ev)[:, :, :, None, :])
                ev = ev + bt[..., None, None] * kt[:, :, None, :, None] * ut[:, None, :, None, :]
                ek = a[..., None] * ek + delta[:, :, None, :, None] * ut[:, None, :, None, :]
            S = S + kt[..., None] * delta[:, :, None, :]
        out.ev[i], out.ek[i] = ev, ek
        out.utail[i] = u_ext[:, -(K - 1):].clone()
        out.ulast[i] = torch.cat([out.ulast.get(i, torch.zeros(B, K, din, device=u.device)), u], 1)[:, -K:].clone()
        out.kscale[i] = float((1.0 / k_raw.norm(dim=-1).clamp(min=1e-6)).mean())
    return out


def _plain_chunk():
    """transformers' chunked gated delta rule in plain torch (the module attribute is wrapped)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    f = M.torch_chunk_gated_delta_rule
    while hasattr(f, "__wrapped__"):
        f = f.__wrapped__
    return f


@torch.no_grad()
def update(traces: GDNTraces, recs: dict, decoder, start: int = 0) -> GDNTraces:
    """update_reference, vectorized: E_V is itself a gated delta rule state (values u_{t - tau} in place of v),
    so the chunked kernel computes it, one call per conv tap from the previous traces; delta_t comes from the
    rule's own output read at k_t after the write (o_t = S_t^T k_t gives delta_t = beta (v_t - o_t) / (1 - beta));
    E_K, a decayed sum, is one weighted einsum."""
    out = traces.clone()
    rule = _plain_chunk()
    for i, r in recs.items():
        la = decoder.layers[i].linear_attn
        K = la.conv_kernel_size
        u = r["u"].float()
        key, v = r["key"].float(), r["value"].float()
        beta, g = r["beta"].float(), r["g"].float()
        B, T, H, dk = key.shape
        din = u.shape[-1]
        tail = out.utail.get(i, torch.zeros(B, K - 1, din, device=u.device))
        u_ext = torch.cat([tail, u], 1)
        x = u_ext @ la.in_proj_qkv.weight.float().T
        w = la.conv1d.weight.float()[:, 0]
        pre = sum(w[:, K - 1 - tau] * x[:, K - 1 - tau:K - 1 - tau + T] for tau in range(K))
        sig = torch.sigmoid(pre)
        slope = (sig * (1 + pre * (1 - sig))).mean((0, 1))
        n_seen = out.n_seen.get(i, 0) + B * T
        old = out.slope.get(i, slope)
        out.slope[i] = old + (slope - old) * (B * T) / n_seen
        out.n_seen[i] = n_seen
        # delta from the real rule's output at k (the kernel scales queries by 1 / sqrt(d_k))
        o, _ = rule(key, key, v, g=g, beta=beta, initial_state=r["s0"], output_final_state=False,
                    use_qk_l2norm_in_kernel=True)
        o = o.float() * dk ** 0.5
        bb = beta[..., None]
        delta = bb * (v - o) / (1.0 - bb).clamp(min=1e-4)  # (B, T, H, d_v)
        ks, gs, bs, ds = key[:, start:], g[:, start:], beta[:, start:], delta[:, start:]
        Ts = T - start
        ev = out.ev.get(i, torch.zeros(B, H, K, dk, din, device=u.device))
        ek = out.ek.get(i, torch.zeros(B, H, K, v.shape[-1], din, device=u.device))
        cg = gs.cumsum(1)  # (B, Ts, H)
        g_all = cg[:, -1]  # (B, H)
        wt = (g_all[:, None] - cg).exp()  # each token's decay to the end
        ev_new, ek_new = [], []
        for tau in range(K):
            val = u_ext[:, start + K - 1 - tau:T + K - 1 - tau]  # (B, Ts, d_in): u_{t - tau}
            val_h = val[:, :, None, :].expand(B, Ts, H, din).contiguous()
            _, e = rule(ks, ks, val_h, g=gs, beta=bs, initial_state=ev[:, :, tau].contiguous(),
                        output_final_state=True, use_qk_l2norm_in_kernel=True)
            ev_new.append(e.float())
            ek_new.append(g_all.exp()[..., None, None] * ek[:, :, tau]
                          + torch.einsum("bth,bthv,btd->bhvd", wt, ds, val))
        out.ev[i], out.ek[i] = torch.stack(ev_new, 2), torch.stack(ek_new, 2)
        out.utail[i] = u_ext[:, -(K - 1):].clone()
        out.ulast[i] = torch.cat([out.ulast.get(i, torch.zeros(B, K, din, device=u.device)), u], 1)[:, -K:].clone()
        out.kscale[i] = float((1.0 / key.norm(dim=-1).clamp(min=1e-6)).mean())
    return out


def leaf_states(carry) -> list:
    """Make the carry's Gated DeltaNet states (recurrent state and conv state) leaves that collect their
    gradients (in place); returns (layer, recurrent leaf, conv leaf)."""
    leaves = []
    for i, s in enumerate(carry.rec_in):
        if s is not None:
            carry.rec_in[i] = s.detach().requires_grad_(True)
            c = carry.conv_in[i]
            if c is not None:
                carry.conv_in[i] = c.detach().requires_grad_(True)
            leaves.append((i, carry.rec_in[i], carry.conv_in[i]))
    return leaves


@torch.no_grad()
def credit(decoder, traces: GDNTraces, leaves: list, conv: bool = True) -> None:
    """Add the e-BPTT credit to in_proj_qkv's .grad, from each leaf's gradient (after backward): the recurrent
    state's into the k and v rows, and (conv) the carried conv state's into every row, exactly."""
    for i, s0, c0 in leaves:
        G = s0.grad
        if G is None or i not in traces.ev:
            continue
        la = decoder.layers[i].linear_attn
        W = la.in_proj_qkv.weight
        if W.grad is None:
            W.grad = torch.zeros_like(W)
        if conv and c0 is not None and c0.grad is not None and i in traces.ulast:
            # the carried conv state is W u of the last K inputs (before the conv): exact, all of q, k, v
            W.grad += torch.einsum("bck,bkd->cd", c0.grad.float(), traces.ulast[i][:, -c0.shape[-1]:]).to(W.dtype)
        K, kd, H, Hk = la.conv_kernel_size, la.key_dim, la.num_v_heads, la.num_k_heads
        w = la.conv1d.weight.float()[:, 0]  # (C, K)
        lag = torch.stack([w[:, K - 1 - tau] for tau in range(K)], 1)  # (C, K): channel c's weight at lag tau
        G = G.float()
        xv = torch.einsum("bhkv,bhtkd->htvd", G, traces.ev[i])  # (H, K, d_v, d_in)
        wv = lag[2 * kd:].reshape(H, la.head_v_dim, K)
        g_v = torch.einsum("htvd,hvt->hvd", xv, wv).reshape(la.value_dim, -1) * traces.slope[i][2 * kd:, None]
        xk = torch.einsum("bhkv,bhtvd->htkd", G, traces.ek[i])  # (H_v, K, d_k, d_in)
        xk = xk.reshape(Hk, H // Hk, K, la.head_k_dim, -1).sum(1)  # per key head (keys are shared by groups)
        wk = lag[kd:2 * kd].reshape(Hk, la.head_k_dim, K)
        g_k = (torch.einsum("htkd,hkt->hkd", xk, wk).reshape(kd, -1) * traces.slope[i][kd:2 * kd, None]
               * traces.kscale[i])
        W.grad[kd:2 * kd] += g_k.to(W.dtype)
        W.grad[2 * kd:] += g_v.to(W.dtype)
