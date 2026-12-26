import torch

from sili_quartz.agent.hybrid import HybridDecoder, hybrid_config


def _dec(full_every=4, layers=4, init="lecun"):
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


def test_zero_init_unlocks_with_energy_at_every_weight_input():
    # zero decoder, zero input, zero head: only energy's forced firing can move anything. Within 60 steps
    # every decoder weight gets a gradient (with the MLP SiLU as the only site, none ever does) except
    # the one that reads the zero input directly
    from sili_quartz.agent.agent import decoder_energy

    torch.manual_seed(0)
    dec = HybridDecoder(hybrid_config(width=64, layers=4, heads=2, kv_heads=1, mlp=128, full_every=2), "zero")
    head = torch.nn.Linear(64, 5)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    energy = decoder_energy(dec)
    opt = torch.optim.Adam([*dec.parameters(), *head.parameters()], lr=3e-4)
    tgt = torch.randint(0, 5, (2, 32))
    got = set()
    for step in range(60):
        energy.begin_step(seed=step, at_rest=False)
        h, _, _ = dec(torch.zeros(2, 32, 64))
        opt.zero_grad()
        torch.nn.functional.cross_entropy(head(h).flatten(0, 1), tgt.flatten()).backward()
        got |= {n for n, p in dec.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        opt.step()
        energy.end_step()
    # layer 0's input norm scales the decoder's input itself, 0 here (in the agent, `inp` of the frames)
    want = {n for n, _ in dec.named_parameters()} - {"layers.0.input_layernorm.weight"}
    assert want <= got, sorted(want - got)


def test_a_dropped_carry_is_freed_without_a_gc_pass():
    # no reference cycle: a forward's carry (and the graph its states hold) goes as soon as it is dropped
    import gc
    import weakref

    dec = _dec(full_every=100, layers=2)
    x = torch.randn(2, 10, 64, dtype=torch.float64, requires_grad=True)
    gc.disable()
    try:
        _, _, c = dec(x)
        nxt = c.next()
        ref = weakref.ref(c)
        del c
        assert ref() is None
        assert all(s.untyped_storage().nbytes() == s.numel() * s.element_size() for s in nxt.conv_in if s is not None)
    finally:
        gc.enable()


def test_cached_steps_match_one_forward():
    # acting step by step with the attention cache (and the recurrent carry) gives the outputs of one forward
    from sili_quartz.agent.hybrid import Carry

    dec = _dec(full_every=2, layers=4)  # attention in layers 1 and 3
    x = torch.randn(2, 14, 64, dtype=torch.float64)
    whole, _, _ = dec(x)
    c = Carry(len(dec.layers), kv={})
    outs = []
    h, _, c = dec(x[:, :6], c)  # a prefix in one call, then one token at a time
    outs.append(h)
    for t in range(6, 14):
        h, _, c = dec(x[:, t:t + 1], c.cont())
        outs.append(h)
    stepped = torch.cat(outs, 1)
    assert torch.allclose(whole, stepped, atol=1e-5), float((whole - stepped).abs().max())
