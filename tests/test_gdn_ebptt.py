"""e-BPTT for the hybrid decoder's Gated DeltaNet layers (models/gdn_ebptt.py) against true backprop through a
segment boundary: two segments run jointly give the full gradient; minus the second segment's gradient with
its start state detached leaves the cross-boundary part, which the credit (traces from the first segment x
dL/dS_0 of the second) should point along."""

import torch

from sili_quartz.agent.hybrid import Carry, HybridDecoder, hybrid_config
from sili_quartz.models import gdn_ebptt as E


def _dec(seed=0):
    torch.manual_seed(seed)
    return HybridDecoder(hybrid_config(width=64, layers=2, heads=2, kv_heads=1, mlp=128, full_every=100), "lecun")


def _cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def _cross_and_credit(seed=0, t1=24, t2=32):
    dec = _dec(seed)
    g = torch.Generator().manual_seed(seed + 1)
    x1, x2 = torch.randn(2, t1, 64, generator=g), torch.randn(2, t2, 64, generator=g)
    w = torch.randn(2, t2, 64, generator=g)
    params = [la.in_proj_qkv.weight for _, la in E.gdn_layers(dec)]

    def loss_of(h):
        return (h * w).sum()

    # true: both segments, gradient through the boundary
    h1, _, c1 = dec(x1)
    h2, _, _ = dec(x2, Carry(len(dec.layers), c1.conv_out, c1.rec_out))  # the end states, not detached
    full = torch.autograd.grad(loss_of(h2), params)
    # within the second segment only (start state detached)
    _, _, c1d = dec(x1)
    c1d = c1d.next()
    h2d, _, _ = dec(x2, c1d)
    inner = torch.autograd.grad(loss_of(h2d), params)
    cross = [f - i for f, i in zip(full, inner)]
    # e-BPTT: traces over the first segment, dL/dS_0 from the second
    with torch.no_grad(), E.record(dec) as recs:
        _, _, c1r = dec(x1)
    tr = E.update(E.GDNTraces(), recs, dec)
    c = c1r.next()
    leaves = E.leaf_states(c)
    for p in dec.parameters():
        p.grad = None
    h2e, _, _ = dec(x2, c)
    loss_of(h2e).backward()
    inner_grads = [p.grad.clone() for p in params]
    E.credit(dec, tr, leaves)
    credit = [p.grad - ig for p, ig in zip(params, inner_grads)]
    return dec, cross, credit


def test_credit_points_along_the_true_cross_boundary_gradient():
    dec, cross, credit = _cross_and_credit()
    for (_, la), cr, ct in zip(E.gdn_layers(dec), cross, credit):
        kd = la.key_dim
        v_cos = _cos(cr[2 * kd:], ct[2 * kd:])
        k_cos = _cos(cr[kd:2 * kd], ct[kd:2 * kd])
        print(f"layer v cos {v_cos:.3f}  k cos {k_cos:.3f}  |credit|/|true| v "
              f"{float(ct[2 * kd:].norm() / cr[2 * kd:].norm()):.2f}")
        q_cos = _cos(cr[:kd], ct[:kd])
        print(f"  q cos {q_cos:.3f}")
        assert v_cos > 0.8, v_cos
        assert k_cos > 0.8, k_cos
        assert q_cos > 0.8, q_cos  # queries reach the next segment only through the carried conv state (exact)


def test_state_credit_alone_points_along_the_path_through_the_state():
    # the recurrent state's credit (conv carry left out) against the true gradient through the state only
    torch.manual_seed(0)
    dec = _dec(0)
    g = torch.Generator().manual_seed(1)
    x1, x2, w = torch.randn(2, 24, 64, generator=g), torch.randn(2, 32, 64, generator=g), None
    w = torch.randn(2, 32, 64, generator=g)
    params = [la.in_proj_qkv.weight for _, la in E.gdn_layers(dec)]

    def grad_through(keep_rec):
        _, _, c1 = dec(x1)
        rec = [r if keep_rec or r is None else r.detach() for r in c1.rec_out]
        conv = [c if c is None else c.detach() for c in c1.conv_out]
        h2, _, _ = dec(x2, Carry(len(dec.layers), conv, rec))
        return torch.autograd.grad((h2 * w).sum(), params)

    via_state = [a - b for a, b in zip(grad_through(True), grad_through(False))]
    with torch.no_grad(), E.record(dec) as recs:
        _, _, c1r = dec(x1)
    tr = E.update(E.GDNTraces(), recs, dec)
    c = c1r.next()
    leaves = E.leaf_states(c)
    for p in dec.parameters():
        p.grad = None
    h2e, _, _ = dec(x2, c)
    (h2e * w).sum().backward()
    before = [p.grad.clone() for p in params]
    E.credit(dec, tr, leaves, conv=False)
    for (_, la), vs, p, b in zip(E.gdn_layers(dec), via_state, params, before):
        kd, ct = la.key_dim, p.grad - b
        v_cos, k_cos = _cos(vs[2 * kd:], ct[2 * kd:]), _cos(vs[kd:2 * kd], ct[kd:2 * kd])
        print(f"state path: v cos {v_cos:.3f}  k cos {k_cos:.3f}")
        assert v_cos > 0.85 and k_cos > 0.75, (v_cos, k_cos)


def test_traces_are_continued_not_restarted():
    # updating over two halves equals one update over the whole (the prefix-skip form included)
    dec = _dec(3)
    x = torch.randn(2, 20, 64)
    with torch.no_grad(), E.record(dec) as recs:
        dec(x)
    whole = E.update(E.GDNTraces(), recs, dec)
    with torch.no_grad(), E.record(dec) as r1:
        _, _, c = dec(x[:, :12])
    with torch.no_grad(), E.record(dec) as r2:
        dec(x[:, 12:], c.next())
    halves = E.update(E.update(E.GDNTraces(), r1, dec), r2, dec)
    for i in whole.ev:
        assert torch.allclose(whole.ev[i], halves.ev[i], atol=1e-4)
        assert torch.allclose(whole.ek[i], halves.ek[i], atol=1e-4)


def test_vectorized_update_matches_the_token_loop():
    dec = _dec(5)
    g = torch.Generator().manual_seed(7)
    x1, x2 = torch.randn(2, 40, 64, generator=g), torch.randn(2, 30, 64, generator=g)
    with torch.no_grad(), E.record(dec) as r1:
        _, _, c = dec(x1)
    with torch.no_grad(), E.record(dec) as r2:  # a window: the first 10 tokens a prefix already in the traces
        dec(x2, c.next())
    ref = E.update_reference(E.update_reference(E.GDNTraces(), r1, dec), r2, dec, start=10)
    fast = E.update(E.update(E.GDNTraces(), r1, dec), r2, dec, start=10)
    for i in ref.ev:
        for a_, b_ in ((ref.ev[i], fast.ev[i]), (ref.ek[i], fast.ek[i])):
            err = float((a_ - b_).norm() / a_.norm())
            print(f"layer {i}: relative error {err:.2e}")
            assert err < 1e-3, err
        assert torch.allclose(ref.slope[i], fast.slope[i], atol=1e-5)


def test_recordings_are_freed_without_the_cycle_collector():
    import gc
    import weakref

    dec = _dec()
    gc.disable()
    try:
        with torch.no_grad(), E.record(dec) as recs:
            dec(torch.randn(2, 8, 64))
        ref = weakref.ref(next(iter(recs.values()))["u"])
        del recs
        assert ref() is None
    finally:
        gc.enable()
