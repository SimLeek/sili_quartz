import importlib.util
from pathlib import Path

import numpy as np


def _probe():
    path = Path(__file__).resolve().parents[1] / "tools" / "probes" / "layer_diversity_probe.py"
    spec = importlib.util.spec_from_file_location("layer_diversity_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_effective_directions_counts_the_spread_directions():
    m = _probe()
    rng = np.random.default_rng(0)
    one = rng.normal(size=(50, 1)) * rng.normal(size=(1, 32))          # every frame on one line
    assert m.effective_directions(one) < 1.01
    four = rng.normal(size=(400, 4)) @ np.linalg.qr(rng.normal(size=(32, 4)))[0].T  # 4 equal directions
    assert 3.8 < m.effective_directions(four) < 4.01


def test_parse_layers_is_one_based_and_defaults_to_the_middle_third():
    m = _probe()
    assert m.parse_layers(None, 24) == list(range(8, 16))
    assert m.parse_layers("9-16", 24) == list(range(8, 16))
    assert m.parse_layers("12", 24) == [11]
    assert m.parse_layers("1,24,30", 24) == [0, 23]


def test_redundant_neurons_do_not_raise_diversity():
    m = _probe()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 8))
    dup = np.concatenate([x, x], 1)  # the same content on twice the neurons
    assert abs(m.participation_ratio(dup) - m.participation_ratio(x)) < 1e-9
    assert abs(m.effective_directions(dup) - m.effective_directions(x)) < 1e-9


def test_neuron_spread_and_usage_overlap():
    m = _probe()
    assert abs(m.neuron_spread(np.ones(10)) - 1.0) < 1e-9
    assert abs(m.neuron_spread(np.eye(10)[0]) - 0.1) < 1e-9
    same = np.tile(np.arange(1.0, 6.0), (4, 1))
    assert abs(m.usage_overlap(same) - 1.0) < 1e-9
    disjoint = np.eye(4)
    assert abs(m.usage_overlap(disjoint)) < 1e-9


def test_neuron_redundancy_finds_planted_duplicates():
    m = _probe()
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 20))
    mean_free, dup_free = m.neuron_redundancy(x)
    y = np.concatenate([x, x[:, :5]], 1)  # 5 duplicated neurons
    mean_dup, dup_dup = m.neuron_redundancy(y)
    assert dup_free == 0.0 and dup_dup > 0.0 and mean_dup > mean_free


def test_layer_stats_uses_both_frames_of_each_pair_once():
    import torch

    m = _probe()
    rng = np.random.default_rng(1)
    vec = {}

    class Frame:  # stands in for a PIL image; identity is what layer_stats dedupes on
        pass

    def fake_block_outputs(_model, _proc, _system, frame, mlp_out=None, act_out=None):
        v = vec.setdefault(id(frame), torch.tensor(rng.normal(size=(3, 8)), dtype=torch.float32))
        if mlp_out is not None:
            mlp_out.extend([v, v])
        if act_out is not None:
            act_out.extend([v, v])
        return [v, v * 2]

    m.block_outputs = fake_block_outputs
    a, b, c, d = Frame(), Frame(), Frame(), Frame()
    st = m.layer_stats(None, None, "", [(a, b), (b, c), (c, d)])
    assert st["frames"] == 4  # a, b, c, d; b and c shared by two pairs count once
    assert len(st["change"]) == 2 and len(st["diversity"]) == 2



def test_neuron_width_ignores_duplicate_and_dead_neurons():
    import torch

    m = _probe()
    rng = np.random.default_rng(2)

    class Frame:
        pass

    def acts(n):  # 6 neurons on n patches: 4 independent, a copy of neuron 0, one dead
        x = rng.normal(size=(n, 4))
        return torch.tensor(np.concatenate([x, x[:, :1], np.zeros((n, 1))], 1), dtype=torch.float32)

    store = {}

    def fake_block_outputs(_model, _proc, _system, frame, mlp_out=None, act_out=None):
        a = store.setdefault(id(frame), acts(16))
        if mlp_out is not None:
            mlp_out.append(a)
        if act_out is not None:
            act_out.append(a)
        return [a]

    m.block_outputs = fake_block_outputs
    frames = [Frame() for _ in range(40)]
    st = m.layer_stats(None, None, "", list(zip(frames[::2], frames[1::2])))
    assert st["act_neurons"] == 6 and st["dead_share"][0] == round(1 / 6, 5)
    assert 3.0 < st["neuron_eff_width"][0] < 4.5  # about 4 directions, not 6
    assert st["on_rare_share"][0]["0.0"] == round(1 / 6, 5)  # the zero neuron is never > 0
    assert st["dormant_share"][0]["0.0"] == round(1 / 6, 5)
    assert st["act_dup_neurons"][0] == round(2 / 6, 5)  # neuron 0 and its copy
    assert st["act_dup_share"][0] == round(1 / 10, 7)  # 1 of the 10 pairs among the 5 live neurons



def test_dead_share_counts_a_mostly_dead_layer():
    import torch

    m = _probe()
    rng = np.random.default_rng(3)

    class Frame:
        pass

    store = {}

    def fake_block_outputs(_model, _proc, _system, frame, mlp_out=None, act_out=None):
        x = np.zeros((16, 10))
        x[:, :2] = rng.normal(size=(16, 2))  # 8 of 10 neurons never fire
        a = store.setdefault(id(frame), torch.tensor(x, dtype=torch.float32))
        if mlp_out is not None:
            mlp_out.append(a)
        if act_out is not None:
            act_out.append(a)
        return [a]

    m.block_outputs = fake_block_outputs
    frames = [Frame() for _ in range(20)]
    st = m.layer_stats(None, None, "", list(zip(frames[::2], frames[1::2])))
    assert st["dead_share"][0] == 0.8


def test_dead_silu_unit_is_rare_and_dormant_but_not_dead():
    """A SiLU unit whose gate sits near -1.3 outputs about -0.28 everywhere: |h| is never small,
    so dead_share misses it, and so does the dormant ratio at Sokar's tau = 0.025 (its mean |h| is
    ~0.28 / ~1.0 of the layer mean); only the on-frequency sees that it is never > 0."""
    import torch

    m = _probe()
    rng = np.random.default_rng(4)

    class Frame:
        pass

    store = {}

    def fake_block_outputs(_model, _proc, _system, frame, mlp_out=None, act_out=None):
        g = rng.normal(size=(16, 4)) * 3.0
        g[:, 3] = -1.28 + 0.05 * rng.normal(size=16)  # the stuck gate
        a = store.setdefault(id(frame), torch.nn.functional.silu(torch.tensor(g, dtype=torch.float32)))
        if mlp_out is not None:
            mlp_out.append(a)
        if act_out is not None:
            act_out.append(a)
        return [a]

    m.block_outputs = fake_block_outputs
    frames = [Frame() for _ in range(20)]
    st = m.layer_stats(None, None, "", list(zip(frames[::2], frames[1::2])))
    assert st["dead_share"][0] == 0.0
    assert st["on_rare_share"][0]["0.0"] == 0.25
    assert st["dormant_share"][0]["0.025"] == 0.0
    assert st["act_patches"] == 20 * 16


def test_planted_circuits_graph_measures_match_ground_truth():
    """tools/sims/planted_circuits.py: the nucleus finds exactly the dead and feed-nothing units and
    keeps the rare 4-way ANDs alive; distinct units are exact with exact or ~2 % noisy duplicates;
    the on-frequency calls the ANDs closed and misses the feed-nothing units."""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "tools" / "sims" / "planted_circuits.py"
    spec = importlib.util.spec_from_file_location("planted_circuits", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for jit in (0.0, 0.02):
        for combos, truth in ((True, 28), (False, 8)):
            r = m.measure(combos, 20000, 0, jit)
            assert r["graph_alive_matches_truth"] and r["true_distinct"] == truth
            assert r["self_units_distinct"] == truth
    r = m.measure(True, 20000, 0, 0.0)
    assert r["by_kind"]["and4"]["graph_dead"] == 0 and r["by_kind"]["and4"]["rarely_on"] == 1.0
    assert r["by_kind"]["noise"]["graph_dead"] == 1.0 and r["by_kind"]["noise"]["rarely_on"] == 0.0


def test_nucleus_keeps_ties_together():
    import torch

    from tools.probes.circuit_graph import nucleus

    c = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.1], [3.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    r = nucleus(c, 0.5)
    assert r[0].tolist() == [True, True, True, True, False]  # 2 would carry half; ties keep all 4
    assert r[1].tolist() == [True, False, False, False, False]
    assert not r[2].any()


def test_layer_stats_builds_no_graph():
    """G4_base ran out of memory: a down_proj weight norm taken with grad made every frame's
    contributions keep an autograd graph. layer_stats runs without grad."""
    m = _probe()
    assert getattr(m.layer_stats, "__wrapped__", None) is not None  # wrapped by torch.no_grad
