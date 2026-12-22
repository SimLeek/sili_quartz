import torch

from sili_quartz.agent.hybrid import HybridDecoder, hybrid_config


def _dec(full_every=4, layers=4, init="random"):
    torch.manual_seed(0)
    return HybridDecoder(hybrid_config(width=64, layers=layers, heads=2, kv_heads=1, mlp=128,
                                       full_every=full_every), init).double()


def test_causal():
    dec = _dec()
    x = torch.randn(2, 12, 64, dtype=torch.float64)
    y = x.clone()
    y[:, 8:] = torch.randn(2, 4, 64, dtype=torch.float64)
    a, _, _ = dec(x)
    b, _, _ = dec(y)
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-10)
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_carry_splits_a_segment_exactly():
    # Gated DeltaNet layers only (no full attention): two halves with the carry = one forward, to float32
    # rounding (transformers' delta rule keeps its state in float32 whatever the input dtype)
    dec = _dec(full_every=100, layers=3)
    x = torch.randn(2, 20, 64, dtype=torch.float64)
    whole, _, _ = dec(x)
    h1, _, c1 = dec(x[:, :9])
    h2, _, _ = dec(x[:, 9:], c1.next())
    assert torch.equal(h1, whole[:, :9])
    assert (torch.cat([h1, h2], 1) - whole).abs().max() < 1e-4
    h2_cold, _, _ = dec(x[:, 9:])  # without the carry: far off
    assert (h2_cold - whole[:, 9:]).abs().max() > 1e-2


def test_carry_in_is_not_modified_and_grads_flow():
    dec = _dec()
    x = torch.randn(2, 10, 64, dtype=torch.float64)
    _, _, c = dec(x)
    nxt = c.next()
    before = [None if r is None else r.clone() for r in nxt.rec_in]
    x2 = torch.randn(2, 10, 64, dtype=torch.float64, requires_grad=True)
    h, _, _ = dec(x2, nxt)
    h.square().sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    for r0, r1 in zip(before, nxt.rec_in):
        assert (r0 is None and r1 is None) or torch.equal(r0, r1)


def test_zero_init_layers_add_nothing():
    dec = _dec(init="zero")
    x = torch.randn(1, 5, 64, dtype=torch.float64)
    _, outs, _ = dec(x)
    assert torch.equal(outs[-1], x)  # every layer's update is 0: the residual stream is the input
