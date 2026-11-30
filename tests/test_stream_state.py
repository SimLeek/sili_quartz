"""A training window started from a saved streaming state (sili_quartz/stream_state.py), on a tiny random Qwen3.5."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not torch.cuda.is_available():  # the Gated DeltaNet kernels (fla) are Triton, GPU only
    pytest.skip("needs a GPU", allow_module_level=True)
DEV = "cuda"


def _tiny():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, max_position_embeddings=512)
    torch.manual_seed(0)
    return Qwen3_5ForCausalLM(cfg).float().to(DEV), cfg


def test_window_from_a_snapshot_matches_the_stream_and_trains_under_checkpointing():
    from sili_quartz.stream_state import allow_checkpointed_cache, frozen_cache, snapshot

    model, cfg = _tiny()
    a, b = torch.randint(0, 128, (1, 40), device=DEV), torch.randint(0, 128, (1, 24), device=DEV)
    model.eval()
    with torch.no_grad():
        out_a = model(input_ids=a, use_cache=True)
        snap = snapshot(out_a.past_key_values, cfg.layer_types)
        cont = model(input_ids=b, past_key_values=out_a.past_key_values, use_cache=True).logits
        full = model(input_ids=torch.cat([a, b], 1)).logits[:, 40:]
        cold = model(input_ids=b).logits
    assert torch.allclose(cont, full, atol=1e-4)
    assert not torch.allclose(cold, full, atol=1e-2)  # the state matters

    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    allow_checkpointed_cache(model)
    pos = torch.arange(40, 64, device=DEV)[None]
    for _ in range(2):  # the cache is read-only: a second window from the same snapshot is identical
        cache = frozen_cache(snap, cfg)
        logits = model(input_ids=b, past_key_values=cache, position_ids=pos, use_cache=True).logits
        assert torch.allclose(logits, full, atol=1e-4)
    model.zero_grad()
    logits.square().mean().backward()
    g = [p.grad for n, p in model.named_parameters() if "linear_attn" in n and p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g) and any(x.abs().sum() > 0 for x in g)
    assert all(not s.get("rec", torch.zeros(1)).requires_grad for s in snap)
