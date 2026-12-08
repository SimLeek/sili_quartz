"""EnergyDynamics torch port: parity with sili, and the properties the port must keep.

The parity tests need sili__new importable (PYTHONPATH=<dir containing sili/>)
and skip without it. SQ_DEVICE=cuda runs the torch side on a GPU.
"""

import os

import numpy as np
import pytest
import torch

import warnings

from sili_quartz.energy.energy import (REACTIVITY_TOKENS_MAX, REACTIVITY_TOKENS_WARN, EnergyDynamics, abs_slope1_at_zero,
                                       check_reactivity, kl_bernoulli, population_kl, soft_active, unit_kl)

DEVICE = os.environ.get("SQ_DEVICE", "cpu")
N = 128
BASE = {"drive": 0.15, "activation_cost": 0.08, "precision": 0.04, "density": 0.05, "p": 0.5}
CONFIGS = {
    "base": {},
    "low_p": {"p": 0.1, "density": 0.02},
    "p_is_one": {"p": 1.0},
    "decay": {"decay": 0.05},
    "reactive": {"reactivity": 0.5, "setpoint": 0.2},
    "fire_cost": {"fire_cost": 1.5},
    "fire_reset": {"p": 1.0, "fire_reset_to_zero": True},  # p=1: reset energies tie in top-p
    "wake_gradient": {"fire_wake_gradient": 0.3},
    "wake_gate": {"wake_gate_steps": 4},
    "wake_gate_staggered": {"wake_gate_steps": 6, "stagger_wake_init": True},
    "shutoff": {"p": 1.0, "drive": 0.02, "activation_cost": 1.0},
}


class _FixedNoise:
    """Stands in for numpy's Generator so sili gets the draw torch gets."""

    def __init__(self):
        self.value = None

    def normal(self, loc, scale, size):
        return self.value.reshape(size)

    def integers(self, low, high, size):  # staggered init: the draw torch makes from wake_seed=0
        return np.random.RandomState(0).randint(low, high, size)


def _inputs(kind, step, gen):
    h = gen.standard_normal(N).astype(np.float32)
    if kind == "zeros":
        h[:] = 0
    elif kind == "some_zeros":
        h[::4] = 0  # abs slope at exactly 0
    elif kind == "quiet_and_loud":
        h[: N // 2] *= 1e-5  # inside the dead zone: climbs to fire
        h[N // 2 :] *= 8  # drains to shutoff
    elif kind == "changing":
        h *= 0.05 if step % 10 < 5 else 3.0
    return h


@pytest.mark.parametrize("kind", ["gaussian", "zeros", "some_zeros", "quiet_and_loud", "changing"])
@pytest.mark.parametrize("name", CONFIGS)
def test_matches_sili_over_a_trajectory(name, kind):
    sili_energy = pytest.importorskip("sili.energy", reason="needs sili__new on PYTHONPATH")
    from sili.tensor import Tensor as SiliTensor

    # precision 0: sili's KL is a hard-count value with no gradient, ours is differentiable (see the
    # energy.py docstring); everything else must match
    cfg = {"fire_wake_gradient": None} | BASE | CONFIGS[name] | {"precision": 0.0}  # sili's default: no wake
    if kind == "zeros":
        cfg["p"] = 1.0  # all |h| tie, and ties may resolve differently
    fixed = _FixedNoise()
    theirs = sili_energy.EnergyDynamics(**cfg, rng=fixed)
    ours = EnergyDynamics(**cfg)
    gen = np.random.default_rng(0)

    for step in range(60):
        h = _inputs(kind, step, gen)
        noise = gen.normal(0, 0.001, N).astype(np.float32)
        weights = gen.standard_normal(N).astype(np.float32)
        fixed.value = noise

        hs = SiliTensor(h.copy())
        out_s, aux_s, p_s = theirs(hs)
        (aux_s + (out_s * weights).sum()).backward()

        ht = torch.tensor(h, device=DEVICE, requires_grad=True)
        out_t, aux_t, p_t = ours(ht, noise=torch.as_tensor(noise))
        (aux_t + (out_t * torch.as_tensor(weights, device=DEVICE)).sum()).backward()

        where = f"{name}/{kind} step {step}"
        np.testing.assert_allclose(ours.energy.cpu(), theirs.energy, rtol=0, atol=1e-6, err_msg=where)
        np.testing.assert_allclose(out_t.detach().cpu(), out_s.data, rtol=0, atol=1e-6, err_msg=where)
        np.testing.assert_allclose(ht.grad.cpu(), hs.grad, rtol=1e-5, atol=1e-6, err_msg=where)
        assert aux_t.item() == pytest.approx(float(np.asarray(aux_s.data).item()), rel=1e-5, abs=1e-6), where
        assert p_t == pytest.approx(p_s), where
        np.testing.assert_array_equal(ours.kept_indices.cpu(), theirs.kept_indices, err_msg=where)
        np.testing.assert_array_equal(ours.steps_since_fired.cpu(), theirs.steps_since_fired, err_msg=where)


def test_abs_has_slope_one_at_exactly_zero():
    x = torch.tensor([-2.0, -0.0, 0.0, 3.0], device=DEVICE, requires_grad=True)
    y = abs_slope1_at_zero(x)
    y.sum().backward()
    assert y.tolist() == [2.0, 0.0, 0.0, 3.0]
    assert x.grad.tolist() == [-1.0, 1.0, 1.0, 1.0]


def test_zero_activations_get_a_gradient():
    h = torch.zeros(N, device=DEVICE, requires_grad=True)
    _, aux, _ = EnergyDynamics(**BASE)(h)
    aux.backward()
    assert (h.grad != 0).all()


def test_quiet_neurons_fire_and_loud_neurons_shut_off():
    ed = EnergyDynamics(**(BASE | {"p": 1.0, "exploration": 0.0}))
    h = torch.zeros(N, device=DEVICE)
    h[N // 2 :] = 10.0
    fired = shut = False
    for _ in range(30):
        out, _, _ = ed(h)
        fired |= bool((out[: N // 2] == 2.0).all())
        shut |= bool((ed.energy[N // 2 :] == -2.0).all())
    assert fired and shut


def test_top_p_is_a_hard_ceiling():
    ed = EnergyDynamics(**(BASE | {"p": 0.1, "density": 0.02}))
    for _ in range(40):
        out, _, _ = ed(torch.randn(N, device=DEVICE))
        assert (out != 0).sum() <= round(0.1 * N)


def test_awake_overflow_does_not_poison_the_loss():
    ed = EnergyDynamics(**BASE, wake_gate_steps=5)
    h = torch.full((N,), 1e30, device=DEVICE, requires_grad=True)
    out, aux, _ = ed(h)
    aux.backward()
    assert torch.isfinite(aux) and torch.isfinite(h.grad).all()
    assert torch.equal(out, h)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_output_keeps_the_model_dtype_and_energy_stays_fp32(dtype):
    ed = EnergyDynamics(**BASE)
    out, aux, _ = ed(torch.randn(N, device=DEVICE, dtype=dtype))
    assert out.dtype == dtype and ed.energy.dtype == aux.dtype == torch.float32


def test_state_from_inference_mode_can_be_trained_on():
    ed = EnergyDynamics(**BASE)
    with torch.inference_mode():
        ed(torch.randn(N, device=DEVICE))
    h = torch.randn(N, device=DEVICE, requires_grad=True)
    _, aux, _ = ed(h)
    aux.backward()
    assert h.grad is not None and ed.aux_loss.grad_fn is None


def test_state_dict_round_trip():
    a, b = EnergyDynamics(**BASE), EnergyDynamics(**BASE)
    for _ in range(5):
        a(torch.randn(N, device=DEVICE))
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.energy, b.energy) and torch.equal(a.steps_since_fired, b.steps_since_fired)


def _run(ed, steps=20, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    outs, auxes = [], []
    for _ in range(steps):
        h = torch.randn(N, generator=g).to(DEVICE)
        noise = 0.001 * torch.randn(N, generator=g)
        out, aux, _ = ed(h, noise=noise)
        outs.append(out)
        auxes.append(float(aux))
    return outs, auxes


def test_per_unit_kl_follows_precision_by_default_and_zero_turns_it_off():
    assert EnergyDynamics(**BASE).unit_precision == BASE["precision"]
    a_out, a_aux = _run(EnergyDynamics(**(BASE | {"unit_precision": 0.0})))
    b_out, b_aux = _run(EnergyDynamics(**(BASE | {"unit_precision": 0.0, "precision": BASE["precision"]})))
    assert all(torch.equal(x, y) for x, y in zip(a_out, b_out)) and a_aux == b_aux


def test_per_unit_kl_penalizes_units_above_density_without_changing_outputs():
    # p = 1: every loud neuron is kept on every call, so its rate climbs toward 1, far above
    # density 0.05 (two copies of a frequent feature are such neurons: bend_proofs/kl_duplicates)
    cfg = BASE | {"p": 1.0, "unit_precision": 0.0}
    a_out, a_aux = _run(EnergyDynamics(**cfg))
    ed = EnergyDynamics(**(cfg | {"unit_precision": 0.1, "rate_decay": 0.2}))
    b_out, b_aux = _run(ed)
    assert all(torch.equal(x, y) for x, y in zip(a_out, b_out))  # a loss term, not a forward change
    assert b_aux[-1] > a_aux[-1] and float(ed.unit_rate.mean()) > 0.5
    state = ed.get_extra_state()
    ed2 = EnergyDynamics(**(cfg | {"unit_precision": 0.1}))
    ed2.set_extra_state(state)
    assert torch.equal(ed2.unit_rate, ed.unit_rate)


def test_kl_helpers_match_the_sim_formulas():
    g = torch.Generator().manual_seed(0)
    pre = torch.randn(64, 24, generator=g)
    act = soft_active(pre, 0.1, 0.05)
    assert torch.allclose(act, torch.sigmoid((pre - 0.1) / 0.05))
    r = act.mean(1).clamp(1e-5, 1 - 1e-5)
    manual = (r * torch.log(r / 0.1) + (1 - r) * torch.log((1 - r) / 0.9)).mean()
    assert torch.allclose(population_kl(act, 0.1), manual)
    assert torch.allclose(unit_kl(act, 0.1), kl_bernoulli(act.mean(0), 0.1).mean())
    assert float(kl_bernoulli(torch.tensor(0.1), 0.1)) == pytest.approx(0.0, abs=1e-7)


def test_kl_masks_skip_units_that_do_not_count():
    act = torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    mask = torch.tensor([[True, True, False], [True, True, False]])
    assert torch.allclose(population_kl(act, 0.2, mask), kl_bernoulli(torch.tensor([0.5, 0.5]), 0.2).mean())
    assert torch.allclose(unit_kl(act, 0.2, mask), kl_bernoulli(torch.tensor([1.0, 0.0]), 0.2).mean())


def test_population_kl_has_a_gradient_that_quiets_a_busy_layer():
    # p = 1, every unit loud: the active share (~1) sits far above density 0.05, so the KL's
    # gradient lowers |h| (the old hard-count KL had no gradient at all)
    cfg = BASE | {"p": 1.0, "precision": 1.0, "reactivity": 0.0}
    h = torch.full((4, 32), 0.15, device=DEVICE, requires_grad=True)
    _, aux, _ = EnergyDynamics(**cfg)(h)
    aux.backward()
    assert h.grad is not None and bool((h.grad > 0).all())  # descending lowers h


def test_kl_off_gives_no_kl_gradient():
    cfg = BASE | {"p": 1.0, "precision": 0.0, "reactivity": 0.0}
    h = torch.full((4, 32), 0.15, device=DEVICE, requires_grad=True)
    _, aux, _ = EnergyDynamics(**cfg)(h)
    aux.backward()
    assert h.grad is None or bool((h.grad == 0).all())


# -- reactivity x tokens (docs/results/2026-12-08-setpoint-vs-kl.md) ----------------------------


def test_check_reactivity_scales_with_tokens():
    # the same reactivity is fine on a short call and too strong on a long one: the rule is r x T
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_reactivity(1e-4, 256) == pytest.approx(0.0256)  # the sim's good setting: silent
    with pytest.warns(UserWarning, match="reactivity x tokens"):
        check_reactivity(1e-4, 2048)  # 0.2: warns
    with pytest.raises(ValueError, match="collapsed"):
        check_reactivity(1e-4, 20_000)  # 2.0: raises
    assert check_reactivity(1e-4, 20_000, limit=None, warn=False) == pytest.approx(2.0)  # ablations


def test_check_reactivity_thresholds():
    assert REACTIVITY_TOKENS_WARN < REACTIVITY_TOKENS_MAX
    with pytest.raises(ValueError):
        check_reactivity(REACTIVITY_TOKENS_MAX * 1.01, 1)
    with pytest.warns(UserWarning):
        check_reactivity(REACTIVITY_TOKENS_WARN * 1.01, 1)


def test_energy_dynamics_counts_tokens_as_the_leading_dims():
    cfg = BASE | {"p": 1.0, "reactivity": 1e-3}
    with pytest.raises(ValueError, match="EnergyDynamics"):
        EnergyDynamics(**cfg)(torch.randn(2000, 16, device=DEVICE, requires_grad=True))  # 2000 tokens: 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        EnergyDynamics(**cfg)(torch.randn(20, 16, device=DEVICE, requires_grad=True))  # 20 tokens: 0.02
        with torch.no_grad():  # no gradient, no setpoint pull: not checked
            EnergyDynamics(**cfg)(torch.randn(2000, 16, device=DEVICE))
    EnergyDynamics(**(cfg | {"reactivity_limit": None}))(torch.randn(2000, 16, device=DEVICE, requires_grad=True))


def test_good_settings_run_clean():
    # both KLs + the setpoint error at r x T in the good band: no warning, finite, KL and setpoint
    # gradients both present
    cfg = BASE | {"p": 1.0, "precision": 0.05, "unit_precision": 0.05, "density": 0.1, "reactivity": 1e-4,
                  "setpoint": 0.25}
    ed = EnergyDynamics(**cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(5):
            h = (0.2 * torch.randn(256, 24, device=DEVICE)).requires_grad_()
            _, aux, _ = ed(h)
            aux.backward()
            assert torch.isfinite(aux) and torch.isfinite(h.grad).all() and bool((h.grad != 0).any())


def test_wake_gradient_is_on_by_default_and_reaches_fired_neurons():
    from sili_quartz.energy.energy import WAKE_GRADIENT

    ed = EnergyDynamics(**(BASE | {"p": 1.0, "reactivity": 0.0, "precision": 0.0}))
    assert ed.fire_wake_gradient == WAKE_GRADIENT
    ed.energy = torch.full((N,), 1.99, device=DEVICE)  # every neuron fires on this call
    ed.steps_since_fired = torch.zeros(N, dtype=torch.long, device=DEVICE)
    h = torch.zeros(N, device=DEVICE, requires_grad=True)
    out, aux, _ = ed(h, noise=torch.zeros(N))
    aux.backward()
    assert bool((out == 2.0).all()) and torch.allclose(h.grad.abs(), torch.full((N,), WAKE_GRADIENT, device=DEVICE))
