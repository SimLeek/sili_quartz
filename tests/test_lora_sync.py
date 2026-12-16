"""Online learning sync (sili_quartz/rl/lora_sync.py): the actor's weights follow the learner's adapters."""

import copy

import pytest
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


def setup(tmp_path, dtype=torch.float32, rounding="compensated"):
    torch.manual_seed(0)
    actor = Tiny().to(dtype)
    learner = copy.deepcopy(actor).float()
    lora = ContinualLoRA({"a": learner.a, "b": learner.b}, rank=4)
    pub = LoraPublisher(lora, {"norm": learner.norm}, tmp_path)
    app = LoraApplier(actor, tmp_path, background=False, generator=torch.Generator().manual_seed(1), rounding=rounding)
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


@pytest.mark.parametrize("rounding", ["compensated", "stochastic"])
def test_fp16_actor_follows_within_rounding(tmp_path, rounding):
    actor, learner, lora, pub, app = setup(tmp_path, torch.float16, rounding)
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


def ulp16(w: torch.Tensor) -> torch.Tensor:
    w = w.half().abs()
    return (torch.nextafter(w, torch.full_like(w, 65504.0)) - w).float()


def test_compensated_error_stays_under_half_an_ulp_while_stochastic_walks(tmp_path):
    """Many small merges (the online run's regime: each packet moves weights by well under an fp16 ulp):
    the compensated actor stays within half an ulp of the learner, the stochastic one drifts as a random walk."""
    errs = {}
    for rounding in ("compensated", "stochastic"):
        d = tmp_path / rounding
        actor, learner, lora, pub, app = setup(d, torch.float16, rounding)
        for _ in range(150):
            with torch.no_grad():
                for k in lora.B:
                    lora.B[k].add_(torch.randn_like(lora.B[k]) * 1e-4)  # far below an ulp per step
            pub.publish()
            app.poll()
            app.drain()
        want = effective(learner, lora, "a")
        big = want.abs() > 1e-2  # normal fp16 range for the remainder too (tiny weights: subnormal grid)
        errs[rounding] = ((actor.a.weight.float() - want).abs() / ulp16(want))[big].max().item()
    assert errs["compensated"] <= 0.51, errs  # one nearest rounding of the exact value (+ the remainder's own fp16 step)
    assert errs["stochastic"] > 2.0, errs  # ~sqrt(150) roundings' worth of noise


def test_paced_budget_fits_a_sweep_in_one_packet(tmp_path):
    actor, learner, lora, pub, app = setup(tmp_path)
    assert app.paced_budget(0.4, 9.0, 0.003) == 0.003  # nothing measured yet: the floor
    pub.publish()
    app.poll()
    app.unit_s = 0.002
    units = app.total_units()
    assert units == 2  # two matrices, each one row block
    assert abs(app.paced_budget(0.4, 0.01, 0.0) - units * 0.002 * 0.4 / 0.01) < 1e-12
    assert app.paced_budget(0.4, 9.0, 0.003) == 0.003


def test_weight_return_sets_the_learner_base_to_the_played_weights(tmp_path, monkeypatch):
    """The actor (fp16) returns its merged row blocks while it lags, including across missed merges; after
    each return the learner's effective weight (base + adapter) moves only by the actor's rounding
    (the formula accounts for the adapters the actor has or has not merged: a wrong or missing term moves
    it by a whole adapter, tens of thousands of ulps when the finals were views), and once the actor has
    merged everything the learner plays exactly the actor's weights."""
    import sili_quartz.rl.lora_sync as ls
    from sili_quartz.rl.lora_sync import WeightReturn

    monkeypatch.setattr(ls, "ROW_BLOCK", 64)
    torch.manual_seed(0)
    actor = Tiny().half()
    learner = copy.deepcopy(actor).float()
    lora = ContinualLoRA({"a": learner.a, "b": learner.b}, rank=4)
    pub = LoraPublisher(lora, {"norm": learner.norm}, tmp_path)
    app = LoraApplier(actor, tmp_path, background=False, return_weights=True)
    ret = WeightReturn(lora, pub, tmp_path, background=False)
    applied = 0
    prev = {n: getattr(actor, n).weight.float().clone() for n in ("a", "b")}
    for step in range(1, 30):
        train_step(lora, learner)
        merge = step % 5 == 0
        pub.publish(final=merge)
        if merge:
            lora.merge()
            pub.publish()
        if step % 7 != 0 and not 14 <= step <= 21:  # the actor lags through two merges
            app.poll()
            app.step(min_units=2)
        app.returner.flush()
        ret.poll()
        before = {n: effective(learner, lora, n).clone() for n in ("a", "b")}
        info = ret.apply()
        applied += info["ret_blocks"]
        for n in ("a", "b"):
            # the learner takes the played fp16 weight, not the actor's remainder R: a returned row moves by
            # R(at its previous merge) - R(now), at most half an ulp at each of the two magnitudes
            played = getattr(actor, n).weight.float()
            bound = 0.5 * (ulp16(prev[n]) + ulp16(played)) * 1.01
            moved = (effective(learner, lora, n) - before[n]).abs()
            ok = (played.abs() > 1e-2) & (prev[n].abs() > 1e-2)
            assert (moved <= bound)[ok].all(), (step, n, (moved / bound)[ok].max())
            prev[n] = played.clone()
    assert applied > 10 and ret.skipped == 0
    app.poll()
    app.drain()
    app.returner.flush()
    ret.poll()
    ret.apply()
    for n in ("a", "b"):
        assert torch.allclose(effective(learner, lora, n), getattr(actor, n).weight.float(), atol=1e-6)


class _LockedDict(dict):
    """A dict that records whether `lock` was held at every insert and delete."""

    def __init__(self, lock):
        super().__init__()
        self.lock, self.held = lock, []

    def __setitem__(self, k, v):
        self.held.append(self.lock.locked())
        super().__setitem__(k, v)

    def __delitem__(self, k):
        self.held.append(self.lock.locked())
        super().__delitem__(k)


def test_finals_and_state_change_only_under_the_lock(tmp_path, monkeypatch):
    """The I/O thread inserts finals and reads state while the decision loop drops finals and writes state:
    every change of either happens under the applier's lock."""
    import sili_quartz.rl.lora_sync as ls

    monkeypatch.setattr(ls, "ROW_BLOCK", 64)
    actor, learner, lora, pub, app = setup(tmp_path)
    app.finals, app.state = _LockedDict(app.lock), _LockedDict(app.lock)
    for step in range(1, 13):
        train_step(lora, learner)
        merge = step % 3 == 0
        pub.publish(final=merge)
        if merge:
            lora.merge()
            pub.publish()
        app.poll()
        app.step(min_units=3)
    app.poll()
    app.drain()
    assert app.finals.held and app.state.held and all(app.finals.held) and all(app.state.held)
    assert not app.finals  # all consumed and dropped


def test_weight_return_apply_sees_blocks_written_since_the_last_poll(tmp_path):
    """apply() polls once more itself: a block the actor wrote after the background pass is not left for the
    next optimizer step."""
    from sili_quartz.rl.lora_sync import WeightReturn

    torch.manual_seed(0)
    actor = Tiny().half()
    learner = copy.deepcopy(actor).float()
    lora = ContinualLoRA({"a": learner.a, "b": learner.b}, rank=4)
    pub = LoraPublisher(lora, {"norm": learner.norm}, tmp_path)
    ret = WeightReturn(lora, pub, tmp_path, background=False)
    app = LoraApplier(actor, tmp_path, background=False, return_weights=True)
    train_step(lora, learner)
    pub.publish()
    app.poll()
    app.drain()
    app.returner.flush()
    assert ret.apply()["ret_blocks"] > 0  # no explicit ret.poll()


def test_actor_stop_joins_the_io_thread_and_writes_the_last_blocks(tmp_path):
    torch.manual_seed(0)
    actor = Tiny().half()
    learner = copy.deepcopy(actor).float()
    lora = ContinualLoRA({"a": learner.a, "b": learner.b}, rank=4)
    pub = LoraPublisher(lora, {"norm": learner.norm}, tmp_path)
    app = LoraApplier(actor, tmp_path, background=True, return_weights=True)
    thread = app._thread
    train_step(lora, learner)
    pub.publish()
    app.poll()  # alongside the I/O thread: one poll at a time
    app.drain()
    app.stop()
    assert not thread.is_alive() and app._thread is None
    assert not app.returner.pending and len(list((tmp_path / "back").glob("*.pt"))) == app.returned


def test_actor_ignores_a_previous_runs_packet_under_the_same_name(tmp_path):
    """A run reusing a name finds the old run's live packet (high seq) in the sync dir. The actor starts
    before the learner; it must not take that packet, or it ignores every new packet with a lower seq
    (2026-12-16: 12 runs played without learned weights)."""
    import os
    import time

    torch.manual_seed(0)
    old = Tiny()
    old_lora = ContinualLoRA({"a": old.a, "b": old.b}, rank=4)
    old_pub = LoraPublisher(old_lora, {"norm": old.norm}, tmp_path)
    old_pub.seq = 499
    old_pub.publish()  # seq 500, the previous run's last packet
    past = time.time() - 3600
    os.utime(tmp_path / "live.pt", (past, past))

    actor = Tiny()
    learner = copy.deepcopy(actor)
    app = LoraApplier(actor, tmp_path, background=False, generator=torch.Generator().manual_seed(1))
    app.poll()
    assert app.live is None and app.stale_skipped == 1
    lora = ContinualLoRA({"a": learner.a, "b": learner.b}, rank=4)
    pub = LoraPublisher(lora, {"norm": learner.norm}, tmp_path)  # the new learner, started after the actor
    train_step(lora, learner)
    pub.publish()  # seq 1
    app.poll()
    app.drain()
    assert app.live["seq"] == 1
    for name in ("a", "b"):
        assert torch.allclose(getattr(actor, name).weight, effective(learner, lora, name), atol=1e-5)
