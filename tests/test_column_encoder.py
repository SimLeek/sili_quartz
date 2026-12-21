import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers.models.qwen3_5")

from sili_quartz.vision.column_encoder import (ColumnEncoder, EncoderSpec, activation_mean_gelu_tanh,  # noqa: E402
                                               column_loss, patch_targets, patchify)
from sili_quartz.vision.video_data import moving_squares  # noqa: E402


def test_targets_line_up_with_patchify_tokens():
    s = EncoderSpec()
    frames = torch.randn(2, s.temporal, 3, s.frame, s.frame)
    tok = patchify(frames, s).reshape(-1, 3, s.temporal, s.patch, s.patch)
    pooled = F.avg_pool2d(tok[:, :, -1], s.patch // s.out_px).reshape(tok.shape[0], -1)  # last frame, per token
    torch.testing.assert_close(patch_targets(frames[:, -1], s, s.patch), pooled)


def test_merger_targets_follow_merge_groups():
    s = EncoderSpec()
    frame = torch.randn(1, 3, s.frame, s.frame)
    t_patch = patch_targets(frame, s, s.patch).reshape(-1, s.merge ** 2, 3, s.out_px, s.out_px)
    t_merge = patch_targets(frame, s, s.patch * s.merge).reshape(-1, 3, s.out_px, s.out_px)
    # merged token k covers tokens 4k .. 4k + 3 (row-major 2 x 2): its pooled mean is their pooled mean
    torch.testing.assert_close(t_merge.mean((-1, -2)), t_patch.mean((1, -1, -2)))


def test_zero_init_without_energy_is_silent():
    s = EncoderSpec()
    enc = ColumnEncoder(s, "zero", energy=False)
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
    for _ in range(60):
        loss, _ = column_loss(enc, moving_squares(1, 6, s.frame, rng, "cpu"))
        loss.backward()
        for w in enc.energy.wrappers:
            w.wake_terms = []
    assert fc1.grad is not None and float(fc1.grad.abs().max()) > 0
