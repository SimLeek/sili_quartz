"""Output energy as twitches (sili_quartz/rl/twitch.py): an energy_scan site on the key columns; the rates,
firing, shut-off, gating and the sampler hooks."""

import math

import torch

from sili_quartz.energy.energy_scan import ScanEnergy
from sili_quartz.rl.twitch import Twitch, twitch_rates


def _set(tw, levels):
    tw.energy.states[0] = torch.tensor(levels, dtype=torch.float32)


def test_the_twitch_is_a_scan_energy_site():
    tw = Twitch([[1], [2]], rate_per_min=10.0, hold_s=6.0)
    assert isinstance(tw.energy, ScanEnergy) and tw.energy.sites == [tw.site]
    drive, cost, decay, _ = tw.energy._dose_values(tw.site)  # per second, from the site like any other
    assert math.isclose(drive, tw.drive, rel_tol=1e-9) and math.isclose(cost, tw.cost, rel_tol=1e-9)
    assert math.isclose(decay, drive / 40.0, rel_tol=1e-9)
    tw.end_decision({0: 1.0}, 0.5)
    assert tw.levels() == tw.energy.states[0].tolist()  # the state lives in the energy, nowhere else


def test_rates_hit_the_targets():
    drive, cost = twitch_rates(10.0, 60, 6.0)
    assert math.isclose(drive, 2 * 10 / (60 * 60))
    assert math.isclose(60 * 60.0 / (2.0 / drive), 10.0)  # 60 columns, each firing every 2/drive s: 10 a minute
    assert math.isclose(2.0 / (cost - drive), 6.0)  # a held column: from 0 to -2 in 6 s


def test_an_unused_column_fires_after_two_over_drive_seconds_and_resets():
    tw = Twitch([[5]], rate_per_min=1.0, hold_s=6.0)
    _set(tw, [0.0])
    t_fire = 2.0 / tw.drive  # energy's decay leak (drive / 40 per second) makes it -40 ln(0.95) / 2 = 2.6% later
    fire, tired = tw.end_decision({}, t_fire * 0.99)
    assert fire == [] and tired == []
    fire, tired = tw.end_decision({}, t_fire * 0.045)
    assert fire == [0] and tw.levels() == [0.0] and tw.pending == {0}


def test_a_held_column_tires_after_hold_s_and_is_blocked_once():
    tw = Twitch([[3]], rate_per_min=10.0, hold_s=6.0)
    _set(tw, [0.0])
    t = 0.0
    while True:
        _, tired = tw.end_decision({0: 1.0}, 0.5)
        t += 0.5
        if tired:
            break
    assert 5.5 <= t <= 6.5 + 1e-9  # first release at the hold limit (0.5 s decisions; the decay leak, large
    # with one column, can add one decision)
    assert tw.blocked == {0}
    assert tw.levels() == [-2.0]  # energy holds a shut-off neuron at -2
    _, tired = tw.end_decision({}, 0.5)  # the next decision: released, recharging from -2
    assert tired == [] and tw.blocked == set() and -2.0 < tw.levels()[0] < -1.5  # one column: drive 1/3 per s


def test_adjust_masks_tired_columns_and_forces_a_fired_one_where_allowed():
    tw = Twitch([[1], [2]], rate_per_min=10.0, hold_s=6.0)  # column 0 = token 1, column 1 = token 2
    tw.pending, tw.blocked = {1}, {0}
    logits = torch.tensor([0.0, 5.0, float("-inf"), 1.0])  # column 2 not allowed at this position
    out, forced = tw.adjust(logits)
    assert forced is None and out[1] == float("-inf") and out[3] == 1.0
    out, forced = tw.adjust(torch.tensor([0.0, 5.0, 0.0, 1.0]))
    assert forced == 2
    tw.took(2)
    assert tw.pending == set() and tw.forced == [1]


def test_adjust_never_masks_every_option():
    tw = Twitch([[1]], rate_per_min=10.0, hold_s=6.0)
    tw.blocked = {0}
    logits = torch.tensor([float("-inf"), 3.0])  # the tired column is the only allowed token
    out, _ = tw.adjust(logits)
    assert math.isfinite(float(out[1]))


def test_a_column_with_two_token_forms_is_one_key():
    tw = Twitch([[4, 9]], rate_per_min=10.0, hold_s=6.0)
    tw.pending = {0}
    logits = torch.zeros(10)
    logits[4] = float("-inf")  # only the second form is allowed here
    _, forced = tw.adjust(logits)
    assert forced == 9
    tw.took(9)
    assert tw.forced == [0]
    tw.blocked = {0}
    out, _ = tw.adjust(torch.zeros(10))
    assert out[4] == float("-inf") and out[9] == float("-inf")


def test_no_charge_while_gated_off_but_held_keys_still_tire():
    tw = Twitch([[5], [6]], rate_per_min=60.0, hold_s=6.0)
    _set(tw, [1.9, 0.0])
    fire, _ = tw.end_decision({}, 100.0, charge=False)  # long gated-off stretch: column 0 never reaches 2
    assert fire == [] and abs(tw.levels()[0] - 1.9) < 0.05  # drive_mult 0 also stops the decay (decay = drive/div); noise 0.001 sqrt(100 s)
    t, tired = 0.0, []
    while not tired:
        _, tired = tw.end_decision({1: 1.0}, 0.5, charge=False)
        t += 0.5
    # held without a break: released at the hold limit (below 0 the column recharges at the base drive, so the
    # net drain is cost - drive = 2 / hold_s: hold_s exactly, + one 0.5 s step)
    assert tired == [1] and t <= 6.5
    fire, _ = tw.end_decision({}, 0.5, charge=True)
    assert fire == [0]  # charging again: the column that was nearly full fires


def test_frustration_bursts_decay_repeat_smaller_and_reset():
    from sili_quartz.rl.twitch import FrustrationBursts

    fb = FrustrationBursts(tau_s=60.0, decay_per_burst=0.6, reset_s=180.0)
    lvl, b0 = fb.update(True, 0.0, trigger=-1.0)
    assert b0["index"] == 0 and b0["amp"] == 1.0 and abs(lvl - 1.0) < 1e-12
    lvl, none_ = fb.update(True, 60.0)  # still frustrated: no new burst, the level decays
    assert none_ is None and abs(lvl - math.exp(-1.0)) < 1e-9
    fb.update(False, 70.0)
    lvl, b1 = fb.update(True, 100.0)  # a new onset in the same episode: smaller
    assert b1["index"] == 1 and abs(b1["amp"] - 0.6) < 1e-12
    fb.update(False, 110.0)
    _, b2 = fb.update(True, 110.0 + 181.0)  # after more than reset_s without frustration: full size again
    assert b2["index"] == 0 and b2["amp"] == 1.0
    assert fb.active_id(110.0 + 181.0) == b2["id"]


def test_twitch_drive_scale():
    tw = Twitch([[1]], rate_per_min=6.0, hold_s=6.0)
    _set(tw, [0.0])
    tw.end_decision({}, 10.0, scale=0.5)
    assert tw.site.drive_mult == 0.5  # gating is energy's drive knob
    assert abs(tw.levels()[0] - tw.drive * 0.5 * 10.0) < 0.01


def test_unused_columns_twitch_at_the_target_rate():
    tw = Twitch([[i] for i in range(70)], rate_per_min=10.0, hold_s=6.0, seed=3)
    fires = sum(len(tw.end_decision({}, 0.7)[0]) for _ in range(int(30 * 60 / 0.7)))  # 30 minutes
    assert 10.0 * 30 * 0.85 <= fires <= 10.0 * 30 * 1.05  # ~10 a minute; the decay leak lowers it a few %


def test_a_column_without_tokens_fires_but_is_never_forced_or_masked():
    """--twitch-mouse: a mouse direction is a column with no tokens; it fires like any other, the caller
    applies the fire, and blocking it (tired) masks nothing."""
    tw = Twitch([[1], []], rate_per_min=10.0, hold_s=6.0)
    tw.pending, tw.blocked = {1}, {1}
    logits = torch.tensor([0.0, 5.0, 1.0])
    out, forced = tw.adjust(logits)
    assert forced is None and torch.equal(out, logits)
    _set(tw, [0.0, 1.999])
    fire, _ = tw.end_decision({}, 2.0, scale=1.0)
    assert 1 in fire and 1 in tw.pending


def test_a_tired_column_recharges_while_gated_off_and_never_fires():
    tw = Twitch([[0], [1]], rate_per_min=10.0, hold_s=6.0, seed=0)
    tw.energy.load_states([torch.zeros(2)], "cpu")
    blocked_after = []
    for k in range(400):  # hold column 0 for 40 s, then let go; gated off throughout (no frustration)
        _fire, tired = tw.end_decision({0: 1.0} if k < 200 else {}, 0.2, charge=True, scale=0.0)
        assert not _fire
        if k >= 210:
            blocked_after.append(0 in tired)
    assert not any(blocked_after)  # released: no longer blocked
    # the unused column was never charged toward a twitch: noise dips it below 0, the recharge lifts it back
    assert float(tw.energy.states[0][1]) < 0.2
