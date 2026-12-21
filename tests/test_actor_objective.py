import os

import pytest
import torch

from sili_quartz.rl.actor_objective import (
    Dual, participation_ratio, turn_positions,
)


def test_participation_ratio_isotropic_vs_rank_one():
    g = torch.Generator().manual_seed(0)
    iso = torch.randn(2000, 16, generator=g)
    rank1 = torch.randn(2000, 1, generator=g) * torch.ones(1, 16)
    assert float(participation_ratio(iso)) > 14
    assert float(participation_ratio(rank1)) < 1.01


def test_dual_rises_only_below_floor():
    dual = Dual(frac=0.8, eta=0.1, warmup=3)
    for _ in range(3):
        dual.update(10.0)
    assert dual.floor == pytest.approx(8.0)
    dual.update(9.0)
    assert dual.lam == 0.0
    dual.update(4.0)
    assert dual.lam == pytest.approx(0.05)
    for _ in range(20):
        dual.update(12.0)
    assert dual.lam == 0.0


MODEL = os.path.expanduser("~/models/GameScaling-0.8B-work")


@pytest.mark.skipif(not os.path.isdir(MODEL), reason="needs the GameScaling tokenizer")
def test_turn_positions_on_rendered_conversation():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    msgs = [{"role": "system", "content": "sys"}]
    acts = ["<|action_start|>-12 5 0 ; W ; W ; ; ; ; LB<|action_end|>",
            "<|action_start|>3 0 0 ; ; ; ; ; ; <|action_end|>"]
    for act in acts:
        msgs += [{"role": "user", "content": "current game screen"}, {"role": "assistant", "content": act}]
    ids = tok.apply_chat_template(msgs, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    turns = turn_positions(list(ids), tok, prefill="<|action_start|")
    assert len(turns) == 2
    for t, act in zip(turns, acts):
        assert tok.decode([ids[t["state"]]]) == "<|im_end|>"
        assert ("<|action_start|" + tok.decode([ids[i] for i in t["action"]])) == act


def _out_energy(n_choice: int):
    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    energy = ScanEnergy([ScanSite(torch.nn.Identity(), 1.0, 1.0 / n_choice, 0.0009)])
    energy.out_index = 0
    return energy


def test_flat_token_site_steps_over_tokens_not_rows():
    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    mod = torch.nn.Identity()
    energy = ScanEnergy([ScanSite(mod, 1.0, 1.0, 0.03, flat_tokens=True)])
    energy.set_dose(cost_scale=1.0, noise_scale=0.0)
    out = mod(torch.ones(7, 3))  # (tokens, n), e.g. the vision merger
    assert out.shape == (7, 3)
    assert energy.states[0].numel() == 3  # one state per neuron, not per (token, neuron)


def test_image_means_takes_each_turns_own_image_run():
    from sili_quartz.rl.actor_objective import image_means

    IMG = 99
    ids = [1, IMG, IMG, 2, 5, 3, IMG, IMG, IMG, 2, 5]
    emb = torch.arange(len(ids), dtype=torch.float)[:, None].repeat(1, 2)
    m = image_means(ids, emb, IMG, states=[3, 9])
    assert m[:, 0].tolist() == [1.5, 7.0]


def test_two_sided_dual_pulls_back_from_above_the_ceiling_and_rests_in_the_band():
    dual = Dual(frac=0.8, eta=0.1, warmup=3, two_sided=True)
    for _ in range(3):
        dual.update(1.0)
    assert dual.floor == pytest.approx(0.8) and dual.ceiling == pytest.approx(1.25)
    for _ in range(5):
        dual.update(2.0)  # ran away upward
    assert dual.lam == 0.0 and dual.lam_hi > 0
    h = torch.tensor(2.0, requires_grad=True)
    dual.penalty(h).backward()
    assert h.grad > 0  # descending the penalty lowers the entropy
    for _ in range(200):
        dual.update(1.0)  # back inside the band: both multipliers decay to 0
    assert dual.lam == 0.0 and dual.lam_hi == 0.0
    assert float(dual.penalty(torch.tensor(1.0))) == 0.0


def _chunk_states(n_layers=4, chunk=2, T=30, d=6, seed=0):
    """hs with frames as single image tokens at even positions and the state
    after acting at odd positions; chunk outputs average to the next frame's
    chunk input, with free variation that averages to 0 across the chunk."""
    g = torch.Generator().manual_seed(seed)
    L = 2 * T
    hs = [torch.randn(1, L, d, generator=g) for _ in range(n_layers + 1)]
    for c in range(n_layers // chunk):
        lo = c * chunk
        for t in range(T - 1):
            nxt = hs[lo][0, 2 * (t + 1)]
            free = torch.randn(chunk, d, generator=g)
            free = free - free.mean(0)
            for k in range(chunk):
                hs[lo + k + 1][0, 2 * t + 1] = nxt + free[k]
    return hs, [2 * t + 1 for t in range(T)], [(2 * t, 2 * t + 1) for t in range(T)]


def test_energy_trace_records_the_share_of_intervened_neurons_per_position_and_drive_averages_frames():
    from sili_quartz.rl.actor_objective import energy_drive
    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    lin = torch.nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)], decay_div=40.0)
    en.trace_sites = {0}
    en.set_dose(cost_scale=1.0, noise_scale=0.0)
    # quiet inputs: drive builds up and neurons get forced to fire; loud inputs: cost shuts them off
    quiet = torch.zeros(1, 40, 8)
    loud = torch.full((1, 40, 8), 50.0)
    out = en.apply(0, torch.cat([quiet, loud], 1))
    tr = en.trace[0]
    assert tr.shape == (80,) and float(tr.min()) >= 0 and float(tr.max()) <= 1
    assert float(tr[:40].sum()) > 0 and float(tr[40:].sum()) > 0  # forced firing, then shut-offs
    d = energy_drive(en.trace, [(0, 40), (40, 80)])
    assert len(d) == 2 and all(0 <= x <= 1 for x in d)
    assert out.shape == (1, 80, 8)


def test_energy_states_round_trip_so_a_replay_starts_where_the_actor_was():
    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    def fresh():
        en = ScanEnergy([ScanSite(torch.nn.Identity(), mean=1.0, cost=0.5)], decay_div=40.0)
        en.set_dose(cost_scale=1.0, noise_scale=0.0)
        return en

    actor = fresh()
    quiet = torch.zeros(1, 32, 8)
    actor.apply(0, quiet)  # quiet stretch: drive builds up (fires every 5 tokens; 2 tokens past the last)
    actor.intervened_count()
    snap = actor.snapshot_states()
    a_out = actor.apply(0, quiet[:, :3])
    from_rest, from_snap = fresh(), fresh()
    from_snap.load_states(snap, "cpu")
    assert torch.equal(from_snap.apply(0, quiet[:, :3]), a_out)  # same state, same output
    from_rest.apply(0, quiet[:, :3])
    assert from_snap.intervened_count() > from_rest.intervened_count() == 0.0


def test_intervened_counts_held_shut_offs_too():
    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    en = ScanEnergy([ScanSite(torch.nn.Identity(), mean=1.0, cost=0.5)], decay_div=40.0)
    en.trace_sites = {0}
    en.set_dose(cost_scale=1.0, noise_scale=0.0)
    loud = torch.full((1, 60, 4), 3.0)  # far above the mean: shut off, then held shut
    en.apply(0, loud)
    tr = en.trace[0]
    first = int((tr > 0).nonzero()[0])
    assert float(tr[first:].min()) == 1.0  # every token after the first shut-off counts


def test_column_averaged_energy_spreads_one_neurons_change_over_its_column():
    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    def run(col):
        en = ScanEnergy([ScanSite(torch.nn.Identity(), mean=1.0, cost=0.5)], decay_div=40.0, col=col)
        en.set_dose(cost_scale=1.0, noise_scale=0.0)
        x = torch.ones(1, 12, 8)
        x[..., 0] = 3.0  # one loud neuron: it gets shut off; the other 7 sit at the mean
        return en.apply(0, x), x

    per, x = run(0)
    colv, _ = run(8)
    assert float(per[0, -1, 0]) == 0.0  # per neuron: the loud neuron is silenced outright
    d = colv[0, -1] - x[0, -1]
    assert torch.allclose(d, torch.full((8,), -3.0 / 8))  # its change is shared: -3/8 for every neuron
    off = ScanEnergy([ScanSite(torch.nn.Identity(), mean=1.0, cost=0.5)], col=8)
    off.set_dose(cost_scale=1.0, noise_scale=0.0)
    y = torch.randn(1, 3, 8) * 0.01 + 1.0
    assert torch.allclose(off.apply(0, y), y)  # no intervention, no change


def test_episodic_novelty_is_low_for_a_repeated_frame_high_for_a_new_one_and_causal():
    from sili_quartz.rl.actor_objective import EpisodicNovelty

    g = torch.Generator().manual_seed(0)
    nov = EpisodicNovelty(k=3, memory=100)
    nov(torch.randn(20, 16, generator=g), list(range(20)))  # decisions 0..19
    same = torch.randn(1, 16, generator=g)
    nov(same.repeat(5, 1), list(range(20, 25)))  # one frame seen at decisions 20..24
    repeat = nov(same, [30])[0]
    new = nov(torch.randn(1, 16, generator=g) * 10, [31])[0]
    assert repeat < 0.1 < new
    assert nov(same, [10])[0] > repeat  # at decision 10 those copies were still in the future
    n_before = nov.bank.shape[0]
    nov(same, [30])  # a replayed decision is not stored twice
    assert nov.bank.shape[0] == n_before


def test_reward_mix_puts_drives_on_one_scale_and_passes_a_single_drive_through():
    from sili_quartz.rl.actor_objective import RewardMix

    mix = RewardMix()
    single = {0: 5.0, 1: -2.0}
    assert mix({"energy": single}) == single
    g = torch.Generator().manual_seed(0)
    for _ in range(200):  # one drive in tiny units, one in huge units
        a = {k: float(torch.randn(1, generator=g)) * 1e-3 for k in range(5)}
        b = {k: float(torch.randn(1, generator=g)) * 1e3 for k in range(5)}
        out = mix({"energy": a, "rnd": b})
    sa = mix.stats["energy"]; sb = mix.stats["rnd"]
    za = abs((a[0] - sa[1]) / (sa[2] / sa[0]) ** 0.5)
    zb = abs((b[0] - sb[1]) / (sb[2] / sb[0]) ** 0.5)
    assert abs(out[0] - (((a[0] - sa[1]) / (sa[2] / sa[0]) ** 0.5) + ((b[0] - sb[1]) / (sb[2] / sb[0]) ** 0.5))) < 1e-9
    assert za < 5 and zb < 5  # both standardized: neither swamps the other


def test_per_token_tether_scores_columns_per_patch_against_copy():
    """Columns that equal the next frame's chunk input at each patch score ~0; the
    copy baseline is the change between frames; gradient reaches only the columns."""
    from sili_quartz.rl.actor_objective import PerTokenTether

    torch.manual_seed(0)
    n_layers, chunk, d, P = 4, 2, 6, 5
    runs = [(0, P), (P + 3, 2 * P + 3), (2 * P + 6, 3 * P + 6)]  # three frames of P image tokens
    L = 3 * P + 8
    base = torch.randn(1, L, d)
    hs = [base.clone() for _ in range(n_layers + 1)]
    for lo in range(0, n_layers, chunk):
        for (a, b), (a2, b2) in zip(runs[:-1], runs[1:]):
            for k in range(chunk):  # each layer of the chunk outputs the next frame's chunk input at p
                hs[lo + k + 1][0, a:b] = hs[lo][0, a2:b2]
    hs = [h.requires_grad_(True) for h in hs]
    tether = PerTokenTether(n_layers, chunk=chunk)
    out = tether(hs, runs)
    assert out["tether_tokens"] == 2 * P
    assert max(out["tether_chunk_mse"]) < 1e-6
    assert min(out["tether_chunk_copy_mse"]) > 0.1  # frames differ, so copy is wrong
    out["tether_loss"].backward()
    assert hs[0].grad is None or float(hs[0].grad[0, runs[1][0]:runs[1][1]].abs().sum()) == 0.0  # targets detached

    # unequal image runs (a resolution change) are skipped, not misaligned
    assert tether(hs, [(0, P), (P + 3, P + 5)]) is None


def test_per_token_tether_width_columns_tie_only_group_averages():
    """col_size 8: one value per 8-neuron group; changing neurons inside a group while
    keeping its average leaves the error unchanged."""
    from sili_quartz.rl.actor_objective import PerTokenTether

    torch.manual_seed(1)
    n_layers, chunk, d, P = 2, 2, 16, 4
    runs = [(0, P), (P + 2, 2 * P + 2)]
    hs = [torch.randn(1, 2 * P + 4, d) for _ in range(n_layers + 1)]
    t = PerTokenTether(n_layers, chunk=chunk, col_size=8, d_model=d)
    a = t(hs, runs)["tether_chunk_mse"][0]
    t2 = PerTokenTether(n_layers, chunk=chunk, col_size=8, d_model=d)
    shifted = [h.clone() for h in hs]
    for k in (1, 2):  # +1 on one neuron and -1 on another of the same group: averages unchanged
        shifted[k][0, :P, 0] += 1.0
        shifted[k][0, :P, 1] -= 1.0
    b = t2(shifted, runs)["tether_chunk_mse"][0]
    assert abs(a - b) < 1e-4


def test_per_token_tether_mlp_units_hooks_feed_the_columns():
    """--tether-units mlp: the columns are the MLP hidden units (down_proj input) captured
    by forward hooks; the loss trains the weights that produce them."""
    from types import SimpleNamespace

    from torch import nn

    from sili_quartz.rl.actor_objective import PerTokenTether

    torch.manual_seed(2)
    d, width, n_layers, P = 8, 16, 2, 3

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.up = nn.Linear(d, width)
            self.down_proj = nn.Linear(width, d)

        def forward(self, x):
            return self.down_proj(torch.relu(self.up(x)))

    mlps = nn.ModuleList([MLP() for _ in range(n_layers)])
    model = SimpleNamespace(model=SimpleNamespace(language_model=SimpleNamespace(
        layers=[SimpleNamespace(mlp=m) for m in mlps])))
    tether = PerTokenTether(n_layers, chunk=2, col_size=4, d_model=d, model=model)
    x0 = torch.randn(1, 2 * P + 2, d)
    hs = [x0]
    for m in mlps:
        hs.append(hs[-1] + m(hs[-1]))
    out = tether(hs, [(0, P), (P + 2, 2 * P + 2)])
    assert set(tether.units) == {0, 1}
    assert tether.reduce.shape == (d, width // 4)
    out["tether_loss"].backward()
    assert mlps[0].up.weight.grad is not None and float(mlps[0].up.weight.grad.abs().sum()) > 0


def test_per_token_tether_raw_norm_reads_relative_to_copy():
    """norm none: raw token vectors; copy's error reads 1.0 and perfect columns 0."""
    from sili_quartz.rl.actor_objective import PerTokenTether

    torch.manual_seed(3)
    n_layers, chunk, d, P = 2, 2, 6, 4
    runs = [(0, P), (P + 2, 2 * P + 2)]
    hs = [torch.randn(1, 2 * P + 4, d) for _ in range(n_layers + 1)]
    for k in (1, 2):
        hs[k][0, :P] = hs[0][0, P + 2:2 * P + 2]
    out = PerTokenTether(n_layers, chunk=chunk, norm="none")(hs, runs)
    assert out["tether_chunk_mse"][0] < 1e-6 and abs(out["tether_chunk_copy_mse"][0] - 1.0) < 1e-4


def _frame_hidden_states(n_layers, n_tokens, d, seed):
    """One frame's forward alone: hidden_states[i] = layer i's input, (1, n_tokens, d)."""
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, n_tokens, d, generator=g).requires_grad_(i > 0) for i in range(n_layers + 1)]


@pytest.mark.parametrize("norm", ["bank", "none"])
def test_online_tether_scores_each_frame_on_the_next_and_matches_offline(norm):
    """step(): frame t's column is cached with its graph and scored when frame t+1 arrives, one backward
    per pair. Pair by pair it equals the offline forward over the same frames (the banks too), and the
    gradient reaches frame t's layers only."""
    from sili_quartz.rl.actor_objective import PerTokenTether

    n_layers, chunk, d, P = 4, 2, 6, 5
    frames = [_frame_hidden_states(n_layers, P, d, seed) for seed in range(4)]
    online = PerTokenTether(n_layers, chunk=chunk, norm=norm)
    idx = torch.arange(P)
    outs = [online.step(f, idx) for f in frames]
    assert outs[0] is None and all(o is not None for o in outs[1:])
    outs[1]["tether_loss"].backward()
    assert all(frames[0][i].grad is not None for i in range(1, n_layers + 1))
    assert all(frames[1][i].grad is None for i in range(1, n_layers + 1))  # this frame's column waits

    offline = PerTokenTether(n_layers, chunk=chunk, norm=norm)  # the first pair, offline, fresh banks
    ref = offline([torch.cat([a, b], 1) for a, b in zip(frames[0], frames[1])], [(0, P), (P, 2 * P)])
    assert abs(float(ref["tether_loss"]) - float(outs[1]["tether_loss"])) < 1e-5
    assert ref["tether_chunk_mse"] == outs[1]["tether_chunk_mse"]
    whole = PerTokenTether(n_layers, chunk=chunk, norm=norm)
    whole([torch.cat(list(h), 1) for h in zip(*frames)], [(k * P, (k + 1) * P) for k in range(4)])
    for c in range(online.n_chunks):  # banks hold the same rows in the same order
        assert torch.allclose(whole.bx[c], online.bx[c]) and torch.allclose(whole.by[c], online.by[c])


def test_online_tether_starts_over_on_a_resolution_change_and_reset():
    from sili_quartz.rl.actor_objective import PerTokenTether

    tether = PerTokenTether(4, chunk=2, d_model=6)
    assert tether.step(_frame_hidden_states(4, 5, 6, 0), torch.arange(5)) is None
    assert tether.step(_frame_hidden_states(4, 7, 6, 1), torch.arange(7)) is None  # other token count
    assert tether.step(_frame_hidden_states(4, 7, 6, 2), torch.arange(7)) is not None
    tether.reset()
    assert tether.step(_frame_hidden_states(4, 7, 6, 3), torch.arange(7)) is None


def test_online_tether_slots_score_within_the_turn_as_offline():
    """step_slots(): a stream turn is [slots for the previous frame, this frame]; the column at the slots is
    scored against this frame pooled to the slots' cells in the same call (each chunk against its own
    input), the previous frame pooled as the copy. Equal to the offline slots branch on [frame, slots, frame]."""
    from sili_quartz.rl.actor_objective import PerTokenTether
    from sili_quartz.streaming.query_slots import n_slots

    n_layers, chunk, d, pool = 4, 2, 6, 2
    grid = (1, 8, 12)  # 4 x 6 merged patches -> 2 x 3 slot cells
    P, S = 24, n_slots(grid, pool)
    first = _frame_hidden_states(n_layers, P, d, 5)  # turn 1: its frame (no slots before it)
    second = _frame_hidden_states(n_layers, S + P, d, 6)  # turn 2: slots for frame 1, then frame 2
    online = PerTokenTether(n_layers, chunk=chunk)
    assert online.step_slots(first, torch.arange(0), torch.arange(P), grid, pool) is None
    out = online.step_slots(second, torch.arange(S), torch.arange(S, S + P), grid, pool)
    out["tether_loss"].backward()
    assert all(second[i].grad is not None for i in range(1, n_layers + 1))
    whole = [torch.cat([a, b], 1) for a, b in zip(first, second)]
    ref = PerTokenTether(n_layers, chunk=chunk)(whole, [(0, P), (P + S, 2 * P + S)], slots=[(P, P + S)],
                                                grids=[grid, grid], pool=pool)
    assert abs(float(ref["tether_loss"]) - float(out["tether_loss"])) < 1e-5
    assert ref["tether_chunk_mse"] == out["tether_chunk_mse"]


def _still_last_transition(scale_calls: int) -> list[float]:
    """Online tether, one transition per call (the per-turn learner): moving frames, then a still one."""
    from sili_quartz.rl.actor_objective import PerTokenTether

    torch.manual_seed(0)
    n, d = 6, 8
    t = PerTokenTether(4, chunk=4, n_tethered=1, norm="none", weight="uniform", d_model=d,
                       scale_calls=scale_calls)
    frames = [torch.randn(n, d) for _ in range(4)]
    frames.append(frames[-1].clone())  # copy error 0 on the last transition
    zeros = [torch.zeros(1, n, d)] * 4  # the column predicts 0
    mses = []
    for f_t, f_n in zip(frames, frames[1:]):
        t.reset()  # as the per-turn learner: frame t with its graph, then frame t+1 as the target
        t.step([f_t[None]] + zeros, torch.arange(n))
        mses.append(t.step([f_n[None]] + zeros, torch.arange(n))["tether_mse"])
    return mses


def test_per_turn_tether_scale_pools_recent_transitions_so_a_still_frame_is_not_divided_by_zero():
    one = _still_last_transition(1)
    pooled = _still_last_transition(4)
    assert one[-1] > 1e6  # the still transition alone: copy error 0, the unit ~1e-9
    assert pooled[-1] < 10  # in units of the last 4 transitions' copy error
    assert abs(one[0] - pooled[0]) < 1e-6  # the first call: nothing to pool yet


# --- per-site energy calibration (history/tools/energy_calibrate.py) -------------------------------------


def test_calibrate_site_centres_the_median_and_holds_the_10_90_band():
    from sili_quartz.rl.actor_objective import calibrate_site

    for r10, r50, r90 in [(0.75, 0.93, 1.32), (0.49, 0.73, 0.85), (0.10, 0.54, 1.33), (0.95, 1.0, 1.05)]:
        m, div = calibrate_site(r10, r50, r90)
        assert m > 0 and div > 1
        e = lambda r: div * (1 - r / m)  # noqa: E731  the settled energy of a neuron with ratio r
        assert abs(e(r50) - 1.0) < 1e-9  # the median neuron sits on the setpoint
        assert -2 - 1e-9 <= e(r90) and e(r10) <= 2 + 1e-9  # the 10th-90th percentiles stay inside the limits
        assert min(abs(e(r90) + 2), abs(e(r10) - 2)) < 1e-9  # and the band is no wider than needed


def test_calibrate_site_example_from_the_sandbox():
    from sili_quartz.rl.actor_objective import calibrate_site

    m, div = calibrate_site(0.75, 0.93, 1.32)  # MLP layer 0 on gameplay frames, base model
    assert abs(div - min((2 - 0.75 / 0.93) / (1 - 0.75 / 0.93), (2 + 1.32 / 0.93) / (1.32 / 0.93 - 1))) < 1e-12
    assert abs(m - 0.93 * div / (div - 1)) < 1e-12


def test_scan_site_defaults_keep_the_shared_dose():
    from torch import nn

    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    site = ScanSite(nn.Identity(), mean=0.5, cost=0.03)
    en = ScanEnergy([site], decay_div=40.0)
    drive, cost, decay, _ = en._dose_values(site)
    assert (drive, cost, decay) == (0.03 * 0.5, 0.03, 0.03 * 0.5 / 40.0)
    site.drive_mult, site.decay_div, site.cost_mult = 2.0, 5.0, 3.0
    drive, cost, decay, _ = en._dose_values(site)
    assert abs(cost - 0.09) < 1e-12 and abs(drive - 0.09 * 0.5 * 2.0) < 1e-12 and abs(decay - drive / 5.0) < 1e-12


def test_scan_site_wake_scales_the_dose_like_the_dose_itself():
    from torch import nn

    from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite

    site = ScanSite(nn.Identity(), mean=0.5, cost=0.03)
    en = ScanEnergy([site], decay_div=40.0)
    base = en._dose_values(site)
    site.wake = 2.0
    woke = en._dose_values(site)
    en.mult = (2.0, 1.0, 1.0)
    site.wake = 1.0
    dosed = en._dose_values(site)
    assert all(abs(x - y) < 1e-12 for x, y in zip(woke[:3], dosed[:3]))  # drive, cost, decay as dose x2
    assert abs(woke[0] / base[0] - 2.0) < 1e-12


def test_self_predictor_progress_is_positive_while_learning_then_fades_and_zero_for_noise():
    import torch

    from sili_quartz.energy.controllers import ProgressMeter
    from sili_quartz.rl.actor_objective import SelfPredictor

    torch.manual_seed(0)
    d, L = 32, 8
    sp = SelfPredictor(d, L, groups=8, dim=4, lr=1e-2, seed=0)

    def hs_of(v):  # hidden states (L + 1 layers) with every layer's state token = v
        return tuple(v.view(1, 1, d).expand(1, 1, d) for _ in range(L + 1))

    # a learnable mapping: two states that alternate (a loop)
    a_, b_ = torch.randn(d), torch.randn(d)
    meter = ProgressMeter(windows=(10,))
    prog = []
    for t in range(400):
        x, y = (a_, b_) if t % 2 == 0 else (b_, a_)
        meter.update(sp.step(hs_of(x), 0, hs_of(y), 0))
        prog.append(meter.progress(10))
    assert max(prog[20:100]) > 0.01  # learning: error falling, progress positive
    assert abs(sum(prog[-50:]) / 50) < 1e-3  # learned: progress gone (the loop pays once)

    # noise: fresh random states every step, nothing to learn
    sp2 = SelfPredictor(d, L, groups=8, dim=4, lr=1e-2, seed=1)
    meter2 = ProgressMeter(windows=(10,))
    prog2 = []
    for t in range(400):
        meter2.update(sp2.step(hs_of(torch.randn(d)), 0, hs_of(torch.randn(d)), 0))
        prog2.append(meter2.progress(10))
    assert abs(sum(prog2[100:]) / 300) < 0.05  # no lasting progress on noise


def test_warm_critic_per_head_discount():
    import torch

    from sili_quartz.rl.critic import WarmCritic

    c = WarmCritic(4, ["energy", "progress"], gamma=0.9, gammas={"progress": 0.99})
    assert c.gammas == {"energy": 0.9, "progress": 0.99}
    loss, adv, info = c.step_one(torch.ones(4), {"energy": 0.5, "progress": 1.0}, torch.zeros(4))
    assert torch.isfinite(loss) and "progress" in info
    assert WarmCritic(4, ["energy"], gamma=0.8).gammas == {"energy": 0.8}


def test_reward_mix_standardize_is_the_mix_per_drive():
    from sili_quartz.rl.actor_objective import RewardMix
    a, b = RewardMix(), RewardMix()
    for t, (x, y) in enumerate([(3e4, 1.0), (4e4, -2.0), (2.5e4, 0.5), (5e4, 3.0)]):
        mixed = a({"noop_dev": {0: x}, "energy": {0: y}})[0]
        split = b.standardize("noop_dev", {0: x})[0] + b.standardize("energy", {0: y})[0]
        assert abs(mixed - split) < 1e-9
        if t > 1:
            assert abs(b.stats["noop_dev"][1] - sum((3e4, 4e4, 2.5e4, 5e4)[:t + 1]) / (t + 1)) < 1e-6
            assert abs(b.standardize("x", {0: 1.0})[0]) < 10  # a fresh drive stays finite
