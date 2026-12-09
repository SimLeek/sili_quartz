"""Online learning sync (sili_quartz/rl/lora_sync.py): the actor's weights follow the learner's adapters."""

import copy

import torch
from torch import nn

from sili_quartz.rl.continual import ContinualLoRA
from sili_quartz.rl.lora_sync import LoraApplier, LoraPublisher, stochastic_round


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(16, 40)
        self.b = nn.Linear(40, 8)
        self.norm = nn.Parameter(torch.ones(8))


def effective(t: Tiny, lora: ContinualLoRA, name: str) -> torch.Tensor:
    k = name.replace(".", "_")
    return getattr(t, name).weight + lora.scale * lora.B[k] @ lora.A[k]


def setup(tmp_path, dtype=torch.float32):
    torch.manual_seed(0)
    actor = Tiny().to(dtype)
    learner = copy.deepcopy(actor).float()
    lora = ContinualLoRA({"a": learner.a, "b": learner.b}, rank=4)
    pub = LoraPublisher(lora, {"norm": learner.norm}, tmp_path)
    app = LoraApplier(actor, tmp_path, background=False, generator=torch.Generator().manual_seed(1))
    return actor, learner, lora, pub, app


@torch.no_grad()
def train_step(lora, learner):
    for k in lora.A:
        lora.A[k].add_(torch.randn_like(lora.A[k]) * 0.05)
        lora.B[k].add_(torch.randn_like(lora.B[k]) * 0.05)
    learner.norm.add_(torch.randn_like(learner.norm) * 0.01)


def test_actor_matches_the_learner_through_merges_and_missed_epochs(tmp_path, monkeypatch):
    import sili_quartz.rl.lora_sync as ls

    monkeypatch.setattr(ls, "ROW_BLOCK", 64)  # several row blocks per matrix
    actor, learner, lora, pub, app = setup(tmp_path)
    for step in range(1, 25):
        train_step(lora, learner)
        merge = step % 5 == 0
        pub.publish(final=merge)
        if merge:
            lora.merge()
            pub.publish()
        if step % 7 != 0 and not 14 <= step <= 21:  # steps the actor misses, two merges among them (15, 20)
            app.poll()
            app.step(min_units=2)  # a little at a time
    app.poll()
    app.drain()
    for name in ("a", "b"):
        assert torch.allclose(getattr(actor, name).weight, effective(learner, lora, name), atol=1e-5)
    assert torch.equal(actor.norm, learner.norm)
    assert lora.merges == 4 and not list(tmp_path.glob("final_*.pt"))  # consumed finals are deleted


def test_fp16_actor_follows_within_rounding(tmp_path):
    actor, learner, lora, pub, app = setup(tmp_path, torch.float16)
    for step in range(1, 13):
        train_step(lora, learner)
        merge = step % 4 == 0
        pub.publish(final=merge)
        if merge:
            lora.merge()
            pub.publish()
        app.poll()
        app.step(min_units=1)
    app.poll()
    app.drain()
    for name in ("a", "b"):
        want = effective(learner, lora, name)
        err = (getattr(actor, name).weight.float() - want).abs().max()
        assert err < 4e-3, err  # a few fp16 steps at |w| < 1


def test_stochastic_round_is_unbiased_and_lands_on_the_grid():
    g = torch.Generator().manual_seed(0)
    w16 = torch.tensor([0.3, -1.7, 1e-3], dtype=torch.float16)
    x = w16.float() + 1e-4 * w16.float().abs()  # an update far below fp16's spacing
    r = torch.stack([stochastic_round(x, torch.float16, g) for _ in range(20000)]).float()
    assert torch.equal(x.half(), w16)  # round-to-nearest loses it entirely
    assert torch.allclose(r.mean(0), x, rtol=2e-5)  # stochastic rounding keeps it in expectation
    assert torch.equal(r.half().float(), r)  # every value is an fp16 number
