import torch
from torch import nn

from sili_quartz.rl.continual import ContinualLoRA
from sili_quartz.rl.step_meter import StepMeter


def _setup(trust=None):
    torch.manual_seed(0)
    lin = nn.Linear(16, 32)
    lora = ContinualLoRA({"lin": lin}, rank=4, seed=0)
    meter = StepMeter({0: (lin, "lin")}, lora, trust=trust)
    return lin, lora, meter


def _step(lin, lora, meter, x, lr):
    meter.begin_step()
    lin(x).pow(2).sum().backward()
    meter.before_update()
    with torch.no_grad():
        for p in lora.parameters():
            if p.grad is not None:
                p -= lr * p.grad
                p.grad = None
    return meter.after_update()


def test_meter_measures_the_steps_move_of_the_output_relative_to_its_spread():
    lin, lora, meter = _setup()
    x = torch.randn(1, 40, 16)
    _step(lin, lora, meter, x, 1e-2)  # B moves from 0 so A gets gradient next time
    with torch.no_grad():
        z0 = lin(x)[0]
    v = _step(lin, lora, meter, x, 1e-2)[0]
    with torch.no_grad():
        z1 = lin(x)[0]
    idx = torch.linspace(0, 39, 40).long()  # all 40 tokens fit in the sample
    want = float(((z1 - z0)[idx].abs().mean(0) / z0.std(0)).median())
    assert abs(v - want) / want < 1e-3


def test_meter_is_inactive_outside_a_training_step():
    lin, lora, meter = _setup()
    lin(torch.randn(1, 8, 16))  # e.g. a probe: not recorded
    assert meter.x == {}
    meter.before_update()
    assert meter.after_update() == {}


def test_trust_scales_a_large_step_back_and_leaves_a_small_one():
    x = torch.randn(1, 40, 16)
    lin, lora, meter = _setup(trust=1e-3)
    _step(lin, lora, meter, x, 1e-1)
    with torch.no_grad():
        z0 = lin(x)[0]
    v = _step(lin, lora, meter, x, 1e-1)[0]
    with torch.no_grad():
        z1 = lin(x)[0]
    after = float(((z1 - z0).abs().mean(0) / z0.std(0)).median())
    assert v > 1e-3 and after < 1.5e-3  # about trust (A and B both scaled: the step is bilinear)
    lin2, lora2, meter2 = _setup(trust=10.0)
    _step(lin2, lora2, meter2, x, 1e-4)
    with torch.no_grad():
        y0 = lin2(x)[0]
    v2 = _step(lin2, lora2, meter2, x, 1e-4)[0]
    assert v2 < 10.0
    with torch.no_grad():
        y1 = lin2(x)[0]
    assert abs(float(((y1 - y0).abs().mean(0) / y0.std(0)).median()) - v2) / v2 < 1e-3  # untouched


def test_review_false_zero_needs_an_undersampled_step():
    """PR #8 review (step_meter.py): with fewer sampled tokens than input dims, an update orthogonal
    to their span leaves z unchanged on them, so the meter reads exactly 0 although the weights
    moved (z does change on other inputs). The meter records the sample size, so it shows."""
    lin, lora, meter = _setup()
    with torch.no_grad():
        lora.B["lin"].normal_()
    x = torch.zeros(1, 4, 16)
    x[0, :, :4] = torch.eye(4)  # 4 tokens spanning dims 0-3 only
    meter.begin_step()
    lin(x)
    meter.before_update()
    other = torch.randn(1, 8, 16)
    with torch.no_grad():
        before = lin(other)
        lora.A["lin"][:, 4:] += 1.0  # moves A only in dims the sampled tokens do not span
        moved = (lin(other) - before).abs().max()
    v = meter.after_update()[0]
    assert v == 0.0 and moved > 0.1
    assert meter.info[0]["tokens"] == 4 < 64


def test_review_flat_neurons_cannot_inflate_the_median():
    """PR #8 review: std(z) clamped at 1e-8 turns a near-constant neuron's tiny move into a huge
    ratio. With most of a site's neurons constant over the sample, the median would be that ratio;
    flat neurons (spread < FLAT x the site's median spread) are left out of the median and counted."""
    from sili_quartz.rl.step_meter import FLAT

    lin, lora, meter = _setup()
    with torch.no_grad():
        lin.weight[:20] = 0.0  # 20 of 32 outputs: the bias on every token
        lora.B["lin"].normal_()
        lora.B["lin"][:20] = 0.0  # and the adapter adds nothing to them yet: exactly flat
    x = torch.randn(1, 40, 16)
    meter.begin_step()
    lin(x)
    meter.before_update()
    with torch.no_grad():
        lora.B["lin"].add_(1e-3 * torch.randn_like(lora.B["lin"]))  # a small real step on every output
    v = meter.after_update()[0]
    assert meter.info[0]["flat"] == 20 / 32 and 0 < FLAT < 1
    assert v < 1.0  # the 12 live outputs' ratio, not ~1e-3 / 1e-8
