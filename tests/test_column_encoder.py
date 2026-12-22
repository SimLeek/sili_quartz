import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.qwen3_5")

from sili_quartz.vision.column_encoder import (ColumnEncoder, EncoderSpec, activation_mean_gelu_tanh,  # noqa: E402
                                               column_loss, patch_targets, patchify, tokens_to_image)
from sili_quartz.vision.video_data import moving_squares  # noqa: E402


def test_targets_line_up_with_patchify_tokens():
    s = EncoderSpec()
    frames = torch.randn(2, s.temporal, 3, s.frame, s.frame)
    tok = patchify(frames, s).reshape(-1, 3, s.temporal, s.patch, s.patch)
    pooled = F.avg_pool2d(tok[:, :, -1], s.patch // s.out_px).reshape(tok.shape[0], -1)  # last frame, per token
    torch.testing.assert_close(patch_targets(frames[:, -1], s, s.patch), pooled)


def test_tokens_to_image_inverts_patch_targets():
    s = EncoderSpec()
    frame = torch.randn(2, 3, s.frame, s.frame)
    for region in (s.patch, s.patch * s.merge):
        img = tokens_to_image(patch_targets(frame, s, region), s, region)
        torch.testing.assert_close(img, F.avg_pool2d(frame, region // s.out_px))


def test_column_averages_depth_then_groups_with_members():
    from sili_quartz.columns import column
    a, b, m = torch.randn(5, 8), torch.randn(5, 8), torch.randn(5, 2)
    want = ((a + b) / 2).reshape(5, 2, 4).mean(-1)
    torch.testing.assert_close(column([a, b], 4), want)
    torch.testing.assert_close(column([a, b], 4, [m]), (want * 2 + m) / 3)
    torch.testing.assert_close(column([a, b], 4, [m], per_neuron=True).mean(-1), (want * 2 + m) / 3)


def test_merger_targets_follow_merge_groups():
    s = EncoderSpec()
    frame = torch.randn(1, 3, s.frame, s.frame)
    t_patch = patch_targets(frame, s, s.patch).reshape(-1, s.merge ** 2, 3, s.out_px, s.out_px)
    t_merge = patch_targets(frame, s, s.patch * s.merge).reshape(-1, 3, s.out_px, s.out_px)
    # merged token k covers tokens 4k .. 4k + 3 (row-major 2 x 2): its pooled mean is their pooled mean
    torch.testing.assert_close(t_merge.mean((-1, -2)), t_patch.mean((1, -1, -2)))


def test_zero_init_without_energy_is_silent():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "zero", energy=False, input_member=False)
    clips = torch.rand(1, 4, 3, s.frame, s.frame) * 2 - 1
    merged, cols = enc(clips)
    assert float(merged.detach().abs().max()) == 0.0 and all(float(c.detach().abs().max()) == 0.0 for c in cols)


def test_energy_fires_a_zero_init_encoder_and_gradients_flow():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "zero", energy=True, dose=1.0)
    rng = np.random.default_rng(0)
    for _ in range(60):  # 5 frames a call: energy charges ~0.012 a frame at dose 1, so it first fires at ~165
        loss, _ = column_loss(enc, moving_squares(1, 6, s.frame, rng, "cpu"))
        loss.backward()  # gradients accumulate: the weight behind a fired activation gets one in that call
    assert float(enc.energy.forced_share()) > 0
    g = enc.model.blocks[-1].mlp.linear_fc2.weight.grad
    assert g is not None and float(g.abs().max()) > 0


def test_random_init_loss_and_stats():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "random", energy=True)
    loss, stats = column_loss(enc, moving_squares(2, 5, s.frame, np.random.default_rng(1), "cpu"))
    assert torch.isfinite(loss)
    assert set(stats) == {f"col{i}{k}" for i in range(s.depth // s.chunk + 1) for k in ("_vs_copy", "_w_vs_copy")}


def test_activation_mean():
    assert abs(activation_mean_gelu_tanh() - 0.3989) < 0.001  # E|gelu(z)|, z ~ N(0, 1)


def test_one_neuron_per_value_is_refused():
    with pytest.raises(AssertionError):
        EncoderSpec(width=48, group=1).check()


def test_local_wake_trains_the_fired_neurons_input_weights_in_a_zero_init_net():
    # zero init: fc2 is 0, so the task gives fc1 no gradient; only the local wake does, after a fire
    s = EncoderSpec()
    enc = ColumnEncoder(s, "zero", energy=True, dose=1.0, local_wake=True)
    rng = np.random.default_rng(0)
    fc1 = enc.model.blocks[0].mlp.linear_fc1.bias  # its input (LayerNorm of a zero stream) is 0 at first: bias only
    params = list(enc.parameters())
    total = torch.zeros_like(fc1)
    for _ in range(60):
        loss, _ = column_loss(enc, moving_squares(1, 6, s.frame, rng, "cpu"))
        for p, g in zip(params, enc.energy.local_wake_grads(params)):
            if g is not None:
                assert any(p is w for blk in enc.model.blocks for w in (blk.mlp.linear_fc1.weight, blk.mlp.linear_fc1.bias)) \
                    or p is enc.model.merger.linear_fc1.weight or p is enc.model.merger.linear_fc1.bias
                if p is fc1:
                    total += g
        loss.backward()
    assert fc1.grad is None or float(fc1.grad.abs().max()) == 0  # the task's backward gives fc1 nothing
    assert float(total.abs().max()) > 0  # the local wake does, and only to fc1 layers


def _energy_grads(enc, clips, params, paired: bool):
    from sili_quartz.energy.energy_scan import paired_backward
    from sili_quartz.vision.column_encoder import clear_energy_logs
    e = enc.energy
    e.record_injections = paired
    clear_energy_logs(e)
    torch.manual_seed(5)
    loss, _ = column_loss(enc, clips)
    if paired:
        return paired_backward(loss, e, params)
    e.inject = False
    task = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    e.inject = True
    energy = torch.autograd.grad(loss * 0.0, params, allow_unused=True)
    return list(task), list(energy)


def test_paired_backward_matches_two_backwards():
    s = EncoderSpec()
    torch.manual_seed(0)
    enc = ColumnEncoder(s, "random", seed=0, energy=True)
    clips = torch.rand(2, 4, 3, s.frame, s.frame) * 2 - 1
    for _ in range(3):  # let the states and setpoints move off rest
        column_loss(enc, clips)
    enc.energy.adapt_rates = False
    saved = enc.energy.snapshot_states()
    params = list(enc.parameters())
    two = _energy_grads(enc, clips, params, paired=False)
    enc.energy.load_states(saved, "cpu")
    one = _energy_grads(enc, clips, params, paired=True)
    for k in range(2):
        nz = 0
        for a, b in zip(two[k], one[k]):
            a = torch.zeros(()) if a is None else a
            b = torch.zeros(()) if b is None else b
            torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-6)
            nz += int(float(a.abs().sum()) > 0)
        assert nz > 0  # both the task's and energy's gradients reach some parameter


def test_input_member_zero_init_predicts_copy_over_k():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "zero", energy=False, input_member=True)
    clips = torch.rand(1, 3, 3, s.frame, s.frame) * 2 - 1
    _, cols = enc(clips)
    wins = 3 - s.temporal + 1
    cur = torch.stack([clips[:, i + s.temporal - 1] for i in range(wins)], 1).reshape(-1, 3, s.frame, s.frame)
    torch.testing.assert_close(cols[0], patch_targets(cur, s, s.patch) / (s.chunk + 1))
    torch.testing.assert_close(cols[-1], patch_targets(cur, s, s.patch * s.merge) / 2)


def test_input_skip_zero_init_predicts_copy():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "zero", energy=False, input_member=False, input_skip=True)
    clips = torch.rand(1, 3, 3, s.frame, s.frame) * 2 - 1
    _, cols = enc(clips)
    wins = 3 - s.temporal + 1
    cur = torch.stack([clips[:, i + s.temporal - 1] for i in range(wins)], 1).reshape(-1, 3, s.frame, s.frame)
    torch.testing.assert_close(cols[0], patch_targets(cur, s, s.patch))
    torch.testing.assert_close(cols[-1], patch_targets(cur, s, s.patch * s.merge))


def test_old_gpu_paths_match_transformers_versions():
    # one_call attention and the linear patch embedding against transformers' per-image attention and Conv3d;
    # float64, so a mismatch is not hidden in float32 summation-order roundoff (gradients reach ~300 here)
    s = EncoderSpec()
    clips = (torch.rand(2, 4, 3, s.frame, s.frame) * 2 - 1).double()
    outs = []
    for attention, patch_embed in (("per_image", "conv"), ("one_call", "linear")):
        enc = ColumnEncoder(s, "random", seed=3, energy=False, attention=attention, patch_embed=patch_embed).double()
        merged, cols = enc(clips)
        (merged.pow(2).sum() + sum(c.pow(2).sum() for c in cols)).backward()
        outs.append((merged.detach(), [c.detach() for c in cols], enc.model.blocks[0].attn.qkv.weight.grad.clone(),
                     sorted(enc.model.state_dict()), enc.model.patch_embed.proj.weight.grad.clone()))
    (m0, c0, g0, k0, p0), (m1, c1, g1, k1, p1) = outs
    torch.testing.assert_close(p1, p0, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(m1, m0, rtol=1e-10, atol=1e-10)
    for a, b in zip(c0, c1):
        torch.testing.assert_close(b, a, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(g1, g0, rtol=1e-10, atol=1e-10)
    assert k0 == k1  # same weights, same checkpoint keys


def test_mlp_columns_average_the_hidden_units_after_energy():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "random", seed=3, energy=True, input_member=True, column_from="mlp")
    seen = []
    hooks = [blk.mlp.act_fn.register_forward_hook(lambda _m, _a, out: seen.append(out))
             for blk in enc.model.blocks]
    enc.keep_neurons = True
    clips = torch.rand(1, 3, 3, s.frame, s.frame) * 2 - 1
    _, cols = enc(clips)
    for h in hooks:
        h.remove()
    wins = 3 - s.temporal + 1
    cur = torch.stack([clips[:, i + s.temporal - 1] for i in range(wins)], 1).reshape(-1, 3, s.frame, s.frame)
    inp = patch_targets(cur, s, s.patch)
    g = s.mlp // s.values
    for c in range(s.depth // s.chunk):
        avg = torch.stack(seen[c * s.chunk:(c + 1) * s.chunk]).mean(0).reshape(-1, s.values, g)
        want = (avg * s.chunk + inp[..., None]) / (s.chunk + 1)
        torch.testing.assert_close(enc.neurons[c], want.detach())
        torch.testing.assert_close(cols[c], want.mean(-1))
    assert enc.neurons[0].shape[-1] == g and enc.neurons[-1].shape[-1] == s.out // s.values


@pytest.mark.parametrize("column_from", ["mlp", "blocks"])
@pytest.mark.parametrize("target", ["copy", "predict"])
def test_energy_target_drives_each_mlp_neuron_toward_its_values_input(target, column_from):
    s = EncoderSpec()
    enc = ColumnEncoder(s, "random", seed=3, energy=True, input_member=True, column_from=column_from,
                        energy_target=target)
    clips = torch.rand(1, 3, 3, s.frame, s.frame)  # pixels in [0, 1]
    enc(clips)
    wins = 3 - s.temporal + 1
    cur = torch.stack([clips[:, i + s.temporal - 1] for i in range(wins)], 1).reshape(-1, 3, s.frame, s.frame)
    inp = patch_targets(cur, s, s.patch).reshape(1, wins, s.grid ** 2, s.values)  # (clip, window, position, value)
    g = s.mlp // s.values
    sites = enc.energy.sites
    for k in range(s.depth):
        st = sites[k]
        assert st.predictive == (target == "predict") and st.rate_tau is None
        em = st.entry_mean.reshape(1, s.grid ** 2, wins, s.mlp)  # rows (clip, position), stepped over windows
        want = (inp.transpose(1, 2).repeat_interleave(g, -1) / st.mean).clamp(min=0.1)
        torch.testing.assert_close(em, want)
    merger = sites[-1]
    assert merger.entry_mean is None and not merger.predictive and merger.rate_tau is not None
