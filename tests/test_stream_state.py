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
    from sili_quartz.streaming.stream_state import allow_checkpointed_cache, frozen_cache, snapshot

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


def test_stream_window_reproduces_the_actors_sampled_log_probs_on_the_real_model():
    """The streaming actor plays 6 frames with a 1-turn KV window; from a snapshot
    after the 2nd, the trainer's stream window (one forward) gives the log-probs
    the actor sampled turns 3-6 with. Thoughts on, so their reconstruction is checked too."""
    import os
    from pathlib import Path

    model_dir = Path(os.environ.get("GS_MODEL_DIR", os.path.expanduser("~/models/GameScaling-0.8B-work")))
    if not (model_dir / "config.json").exists():
        pytest.skip(f"no model at {model_dir}")
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    from sili_quartz.streaming.gamescaling import (
        MINECRAFT_KEYS, MINECRAFT_RULES, PREFILL_REASONING, THINK_AFTER_END, THINK_CLOSE, THINK_OPEN, USER_TEXT,
        StreamingPolicy, action_vocab, build_system_prompt, thought_vocab,
    )
    from sili_quartz.streaming.stream_state import snapshot, stream_window, turn_text

    proc = AutoProcessor.from_pretrained(model_dir)
    tok = proc.tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).to(DEV).eval()
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    # a 1-turn attention window: the actor trims its KV after every decision, the window must replay that
    pol = StreamingPolicy(model, proc, system, temperature=1.0, think_tokens=4, kv_turns=1,
                          generator=torch.Generator(device=DEV).manual_seed(0))
    g = torch.Generator().manual_seed(0)
    frames = [Image.fromarray((torch.rand(360, 640, 3, generator=g) * 255).byte().numpy()) for _ in range(6)]
    rows, snap = [], None
    for i, f in enumerate(frames):
        action, completion = pol.act(f)
        rows.append({"sampled": list(pol.sampled_tokens), "sampled_logp": list(pol.sampled_logp), "raw": completion,
                     "thought": list(pol.thought_tokens), "thought_logp": list(pol.thought_logp)})
        if i == 1:  # after the 2nd turn: the per-turn size (and so the window) is measured
            snap = {"layers": snapshot(pol.cache, pol.decoder.types), "next_pos": pol.next_pos, "owed": pol.owed,
                    "kv_len": pol.kv_len, "sink": pol.sink, "window": pol.window_tokens()}
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    think_ids = {"open": enc(THINK_OPEN), "close": enc(THINK_CLOSE), "after_end": enc(THINK_AFTER_END),
                 "end": tok.convert_tokens_to_ids("</think>")}
    inp, turns, targets = stream_window(model, proc, snap, rows[2:], frames[2:],
                                        turn_text(proc, system, USER_TEXT, PREFILL_REASONING), think_ids)
    with torch.no_grad():
        logits = model(**inp).logits[0].float()
        unmasked = {k: v for k, v in inp.items() if k != "attention_mask"}
        unmasked["past_key_values"] = __import__("sili_quartz.streaming.stream_state", fromlist=["x"]).frozen_cache(
            snap["layers"], model.config.get_text_config(), device=DEV)
        logits_unmasked = model(**unmasked).logits[0].float()
    vocab = torch.tensor(action_vocab(tok), device=DEV)
    tvocab = torch.tensor(thought_vocab(tok), device=DEV)
    diffs = []
    for t, r in zip(turns, rows[2:]):
        assert [int(targets[p]) for p in t["action"]] == r["sampled"]
        assert [int(targets[p]) for p in t["think"]] == r["thought"]
        for pos, key, voc in ((t["action"], "sampled_logp", vocab), (t["think"], "thought_logp", tvocab)):
            if not pos:
                continue
            lp = logits[torch.tensor(pos, device=DEV) - 1][:, voc].log_softmax(-1)
            idx = torch.tensor([int((voc == targets[p]).nonzero()) for p in pos], device=DEV)
            got = lp.gather(1, idx[:, None])[:, 0]
            diffs.append((got - torch.tensor(r[key], device=DEV)).abs())
    d = torch.cat(diffs)
    print(f"stream window vs actor log-probs: {len(d)} tokens, mean |diff| {d.mean():.4f}, max {d.max():.4f}; "
          f"without the trim mask the logits differ by up to {(logits - logits_unmasked).abs().max():.3f}")
    assert d.mean() < 0.02 and d.max() < 0.2


def test_continue_snapshot_carries_the_stream_turn_by_turn():
    """Turn by turn through frozen caches, each next snapshot from the recorded end state: the logits of a
    third chunk equal one uninterrupted stream's (the online learner carries the stream itself)."""
    from sili_quartz.streaming.stream_state import continue_snapshot, frozen_cache, snapshot

    model, cfg = _tiny()
    model.eval()
    parts = [torch.randint(0, 128, (1, n), device=DEV) for n in (40, 24, 16)]
    with torch.no_grad():
        full = model(input_ids=torch.cat(parts, 1)).logits[:, 64:]
        out0 = model(input_ids=parts[0], use_cache=True)
        snap = {"layers": snapshot(out0.past_key_values, cfg.layer_types), "next_pos": 40, "owed": "", "n": 0,
                "kv_len": 40, "sink": 4, "window": 1000}
        cache = frozen_cache(snap["layers"], cfg)
        model(input_ids=parts[1], past_key_values=cache, position_ids=torch.arange(40, 64, device=DEV)[None],
              use_cache=True)
        snap = continue_snapshot(cache, snap, 24, 64, "", 1)
        third = model(input_ids=parts[2], past_key_values=frozen_cache(snap["layers"], cfg),
                      position_ids=torch.arange(64, 80, device=DEV)[None], use_cache=True).logits
    assert snap["kv_len"] == 64 and snap["next_pos"] == 64
    assert torch.allclose(third, full, atol=1e-4)


def test_per_turn_stream_reproduces_the_actors_log_probs_on_the_real_model():
    """The online learner's view: one turn per forward from its own carried snapshot (exact_tail, then
    continue_snapshot), turns 3-6 give the log-probs the actor sampled with, as the one-window replay does."""
    import os
    from pathlib import Path

    model_dir = Path(os.environ.get("GS_MODEL_DIR", os.path.expanduser("~/models/GameScaling-0.8B-work")))
    if not (model_dir / "config.json").exists():
        pytest.skip(f"no model at {model_dir}")
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    from sili_quartz.streaming.gamescaling import (
        MINECRAFT_KEYS, MINECRAFT_RULES, PREFILL_DIRECT, USER_TEXT, StreamingPolicy, action_vocab, build_system_prompt,
    )
    from sili_quartz.streaming.stream_state import continue_snapshot, owed_after, snapshot, stream_window, turn_text

    proc = AutoProcessor.from_pretrained(model_dir)
    tok = proc.tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).to(DEV).eval()
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    pol = StreamingPolicy(model, proc, system, temperature=1.0, kv_turns=1,
                          generator=torch.Generator(device=DEV).manual_seed(0))
    g = torch.Generator().manual_seed(0)
    frames = [Image.fromarray((torch.rand(360, 640, 3, generator=g) * 255).byte().numpy()) for _ in range(6)]
    rows, snap = [], None
    for i, f in enumerate(frames):
        _, completion = pol.act(f)
        rows.append({"sampled": list(pol.sampled_tokens), "sampled_logp": list(pol.sampled_logp), "raw": completion})
        if i == 1:
            snap = {"layers": snapshot(pol.cache, pol.decoder.types), "next_pos": pol.next_pos, "owed": pol.owed,
                    "kv_len": pol.kv_len, "sink": pol.sink, "window": pol.window_tokens(), "n": 1}
    ttext = turn_text(proc, system, USER_TEXT, PREFILL_DIRECT)
    vocab = torch.tensor(action_vocab(tok), device=DEV)
    diffs = []
    for k in range(2, 6):
        inp, turns, targets = stream_window(model, proc, snap, [rows[k]], [frames[k]], ttext, exact_tail=True)
        with torch.no_grad():
            logits = model(**inp).logits[0].float()
        t = turns[0]
        assert [int(targets[p]) for p in t["action"]] == rows[k]["sampled"]
        lp = logits[torch.tensor(t["action"], device=DEV) - 1][:, vocab].log_softmax(-1)
        idx = torch.tensor([int((vocab == targets[p]).nonzero()) for p in t["action"]], device=DEV)
        diffs.append((lp.gather(1, idx[:, None])[:, 0] - torch.tensor(rows[k]["sampled_logp"], device=DEV)).abs())
        snap = continue_snapshot(inp["past_key_values"], snap, inp["input_ids"].shape[1],
                                 int(inp["position_ids"].max()) + 1, owed_after(rows[k], tok), k)
    d = torch.cat(diffs)
    print(f"per-turn stream vs actor log-probs: {len(d)} tokens, mean |diff| {d.mean():.4f}, max {d.max():.4f}")
    assert d.mean() < 0.02 and d.max() < 0.2
