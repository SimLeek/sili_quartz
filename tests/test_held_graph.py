"""What the --per-turn learner relies on (examples/gamescaling_trainer.py, run_per_turn): a forward made under
pass-through saved-tensor hooks can be backpropagated after the optimizer, weight return and the step meter changed
the weights in place, and its gradient then differs from the exact one by about one optimizer step; a held
graph dropped without a backward (a jump or merge) is freed."""

import gc
import weakref

import pytest
import torch

from sili_quartz.rl.continual import ContinualLoRA, held_graph


def _setup():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 8))
    for p in net.parameters():
        p.requires_grad_(False)
    lora = ContinualLoRA({"0": net[0], "2": net[2]}, rank=4)
    with torch.no_grad():
        for k in lora.B:
            lora.B[k].normal_(0, 0.1)
    return net, lora


def _loss(net, x):
    return net(x).pow(2).mean()


def _grads(lora):
    return torch.cat([p.grad.flatten() for p in lora.parameters()])


def test_without_hooks_an_in_place_step_breaks_the_held_graph():
    net, lora = _setup()
    opt = torch.optim.AdamW(lora.parameters(), lr=1e-3)
    held = _loss(net, torch.randn(4, 16))
    _loss(net, torch.randn(4, 16)).backward()
    opt.step()
    with pytest.raises(RuntimeError, match="inplace"):
        held.backward()


@pytest.mark.parametrize("lr", [1e-4, 1e-3])
def test_held_graph_survives_in_place_changes_and_is_one_step_stale(lr):
    net, lora = _setup()
    opt = torch.optim.AdamW(lora.parameters(), lr=lr)
    x_t, x_n = torch.randn(4, 16), torch.randn(4, 16)
    with held_graph():
        held = _loss(net, x_n)  # turn t+1's forward, held
    opt.zero_grad()
    _loss(net, x_t).backward()  # turn t's backward
    with torch.no_grad():
        saved = [p.clone() for p in lora.parameters()]
    opt.step()  # in place
    with torch.no_grad():
        net[0].weight.add_(1e-6 * torch.randn_like(net[0].weight))  # a weight return, in place
    opt.zero_grad()
    held.backward()  # no version error
    stale = _grads(lora)
    # the exact gradient of turn t+1 at the weights its forward used
    with torch.no_grad():
        moved = [p.clone() for p in lora.parameters()]
        for p, s in zip(lora.parameters(), saved):
            p.copy_(s)
    opt.zero_grad()
    _loss(net, x_n).backward()
    exact = _grads(lora)
    step = torch.cat([(m - s).flatten() for m, s in zip(moved, saved)]).norm() / torch.cat(
        [s.flatten() for s in saved]).norm()
    err = ((stale - exact).norm() / exact.norm()).item()
    assert err < 20 * step.item(), (err, step.item())  # off by about one step's size, not by the gradient
    assert torch.nn.functional.cosine_similarity(stale, exact, dim=0) > 0.99


def _dropped_output_alive(hooks) -> bool:
    net, _ = _setup()
    with hooks():
        y = torch.tanh(net(torch.randn(4, 16)))  # tanh saves its own output
    ref = weakref.ref(y)
    del y
    gc.collect()
    return ref() is not None


def test_a_held_graph_dropped_without_backward_is_freed():
    assert not _dropped_output_alive(held_graph)
    # what it guards against: a pack hook returning the tensor itself leaks the dropped graph
    assert _dropped_output_alive(lambda: torch.autograd.graph.saved_tensors_hooks(lambda v: v, lambda v: v))
