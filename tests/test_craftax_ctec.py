import importlib.util
from pathlib import Path

import torch

_spec = importlib.util.spec_from_file_location(
    "craftax_ctec", Path(__file__).resolve().parents[1] / "examples" / "craftax_ctec.py")
ctec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ctec)


def test_positives_stay_in_the_life_and_rollout():
    dones = torch.zeros(10, 3)
    dones[4, 0] = 1  # world 0's life ends at step 4
    idx = ctec.sample_futures(dones, 0.9, torch.Generator().manual_seed(0))
    t = torch.arange(10)[:, None]
    assert (idx >= t).all() and (idx <= 9).all()
    assert (idx[:5, 0] <= 4).all() and (idx[5:, 0] >= 5).all()


def test_mc_reward_ignores_other_lives():
    torch.manual_seed(0)
    critic = ctec.TemporalCritic(6, 3, hidden=8, layers=1, dim=4)
    obs, act = torch.randn(6, 1, 6), torch.randint(0, 3, (6, 1))
    dones = torch.zeros(6, 1)
    dones[2, 0] = 1
    r = ctec.mc_reward(critic, obs, act, dones, 0.3)
    obs2 = obs.clone()
    obs2[3:] = torch.randn(3, 1, 6)  # a different next life changes nothing before the death
    r2 = ctec.mc_reward(critic, obs2, act, dones, 0.3)
    assert torch.allclose(r[:3], r2[:3]) and r[2, 0] == 0 and r[5, 0] == 0


def test_zero_init_ctec_heads_unlock_with_energy_on_their_outputs():
    # phi = psi = 0: every distance is 0, where a distance has no gradient; the energy sites on the heads'
    # outputs (as Agent adds them) fire and give the heads a gradient
    from sili_quartz.agent.agent import CtecHeads, decoder_energy
    from sili_quartz.agent.hybrid import HybridDecoder, hybrid_config
    from sili_quartz.rl.ctec import infonce

    torch.manual_seed(0)
    dec = HybridDecoder(hybrid_config(width=16, layers=2, heads=2, kv_heads=1, mlp=32, full_every=2), "zero")
    heads = CtecHeads(16, "zero")
    energy = decoder_energy(dec, extra=[(heads.phi, "head", 1), (heads.psi, "head", 1)])
    col_q, a_e, col_f = torch.randn(1, 64, 16), torch.randn(1, 64, 16), torch.randn(1, 64, 16)
    got = 0.0
    for step in range(60):
        energy.begin_step(seed=step, at_rest=False)
        heads.zero_grad()
        p, q = heads.encode(col_q, a_e, col_f)
        infonce(p[0], q[0], heads.log_temp)[0].backward()
        got += float(heads.phi.weight.grad.abs().sum() + heads.psi.weight.grad.abs().sum())
        energy.end_step()
    assert got > 0


def test_a_run_saved_mid_way_continues_exactly_as_it_would_have_gone_on(tmp_path):
    """A save request (save.request) after update 1 writes resume.pt; a run started from that file ends with the
    same weights and coverage as the run that went on uninterrupted (CPU: bitwise)."""
    import json
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "examples" / "craftax_ctec.py"), "--critic", "columns", "--core", "hybrid",
           "--context", "2", "--layer-size", "64", "--worlds", "8", "--num-steps", "16", "--total-steps", "512",
           "--device", "cpu", "--seed", "1", "--checkpoint-every", "0"]
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "QUEUE_SHOW": "0"}
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir(), b.mkdir()
    (a / "save.request").touch()
    subprocess.run(cmd + ["--out", str(a)], env=env, cwd=root, check=True, capture_output=True)
    assert not (a / "save.request").exists()
    (b / "resume.pt").write_bytes((a / "resume.pt").read_bytes())
    subprocess.run(cmd + ["--out", str(b)], env=env, cwd=root, check=True, capture_output=True)
    assert (b / "resume.loaded.pt").exists() and not (b / "resume.pt").exists()
    fa, fb = torch.load(a / "final.pt"), torch.load(b / "final.pt")
    for part in fa:
        for k in fa[part]:
            assert torch.equal(fa[part][k], fb[part][k]), (part, k)
    assert json.loads((a / "coverage.json").read_text()) == json.loads((b / "coverage.json").read_text())
