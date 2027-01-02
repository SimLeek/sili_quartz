import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
DEVICE = os.environ.get("SQ_TEST_CUDA", "cuda:0")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="measures CUDA memory")


def _load():
    spec = importlib.util.spec_from_file_location("craftax_agent", ROOT / "examples" / "craftax_agent.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(monkeypatch, out: Path, *extra: str) -> list[dict]:
    mod = _load()
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("QUEUE_SHOW", "0")
    monkeypatch.setattr(sys, "argv", ["craftax_agent.py", "--init", "lecun", "--out", str(out), "--worlds", "4",
                                      "--segment", "8", "--device", DEVICE, "--seed", "3", "--silent",
                                      "--checkpoint-every", "1e9", *extra])
    return mod, lambda: [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()
                         if '"seg"' in x]


@needs_cuda
def test_a_skipped_update_keeps_none_of_its_graph_into_the_next_segment(monkeypatch, tmp_path):
    """Segments 4 and 5 get a non-finite loss (their update is skipped, no backward): the peak GPU memory
    afterwards is the peak before, not two segments' activations at once."""
    mod, rows = _run(monkeypatch, tmp_path, "--segments", "8")
    calls = {"n": 0}
    orig = mod.Agent.predict_next

    def predict_next(self, *args, **kw):
        p = orig(self, *args, **kw)
        if torch.is_grad_enabled():  # the learner's call, one per segment
            calls["n"] += 1
            if calls["n"] in (4, 5):
                return p * float("nan")
        return p

    monkeypatch.setattr(mod.Agent, "predict_next", predict_next)
    torch.zeros(1, device=DEVICE)  # CUDA initialized, then the peak counted from here
    torch.cuda.reset_peak_memory_stats(DEVICE)
    mod.main()
    r = rows()
    assert [x["dec_step_skipped"] for x in r[3:5]] == [True, True]
    assert r[-1]["gpu_gib"] <= r[2]["gpu_gib"] + 0.002, [x["gpu_gib"] for x in r]


def test_the_ppo_ratio_is_against_the_distribution_the_action_was_sampled_from(monkeypatch, tmp_path):
    """With the decoder's energy off, the actor and the learner run the same network: every chosen action's
    log-ratio is 0 while Twitch masks action 0 at every step and forces action 2 at every fifth."""
    if not torch.cuda.is_available():
        monkeypatch.setattr(sys.modules[__name__], "DEVICE", "cpu")
    mod, rows = _run(monkeypatch, tmp_path, "--segments", "4", "--no-decoder-energy", "--reward", "episodic")
    n = {"calls": 0}

    def adjust(self, logits):
        n["calls"] += 1
        lg = logits.clone()
        lg[0] = float("-inf")
        return lg, (2 if n["calls"] % 5 == 0 else None)

    monkeypatch.setattr(mod.Twitch, "adjust", adjust)
    mod.main()
    r = rows()
    assert sum(x["forced"] for x in r) > 0 and all(x["actions"][0] == 0 for x in r)
    ratios = [x["log_ratio_max"] for x in r]
    assert None not in ratios and max(ratios) < 1e-3, ratios


def test_the_policy_loss_is_bounded_whatever_the_ratio():
    """An action the actor gave e^-60 and the learner now likes: clipped for a positive advantage, at most
    dual_clip * |A| for a negative one; a forced step adds nothing."""
    mod = _load()
    lp_new = torch.tensor([-1.0, -1.0, -1.0], requires_grad=True)
    lp_old = torch.tensor([-60.0, -60.0, -60.0])
    chose = torch.tensor([1.0, 1.0, 0.0])
    neg = mod.ppo_policy_loss(lp_new, lp_old, torch.tensor([-2.0, -2.0, -2.0]), chose)
    assert torch.isclose(neg, torch.tensor(6.0))  # dual_clip 3 x |A| 2
    neg.backward()
    assert torch.isfinite(lp_new.grad).all()
    pos = mod.ppo_policy_loss(lp_new.detach(), lp_old, torch.tensor([2.0, 2.0, 100.0]), chose)
    assert torch.isclose(pos, torch.tensor(-1.2 * 2.0))  # (1 + eps) x A; the forced step's A ignored
    lp_old_same = torch.tensor([-1.0, -1.0, -1.0])
    plain = mod.ppo_policy_loss(lp_new.detach(), lp_old_same, torch.tensor([-2.0, 1.0, 5.0]), chose)
    assert torch.isclose(plain, torch.tensor(0.5))  # ratio 1: -(A) mean over the chosen steps


def test_a_run_saved_mid_way_continues_exactly_as_it_would_have_gone_on(tmp_path):
    """A save request (save.request) after segment 1 writes resume.pt; a run started from that file ends with the
    same weights and coverage as the run that went on uninterrupted (CPU: bitwise)."""
    import subprocess

    cmd = [sys.executable, str(ROOT / "examples" / "craftax_agent.py"), "--init", "lecun", "--tonic", "--worlds", "4",
           "--segment", "8", "--segments", "4", "--device", "cpu", "--seed", "1", "--silent",
           "--checkpoint-every", "1e9"]
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "QUEUE_SHOW": "0"}
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir(), b.mkdir()
    (a / "save.request").touch()
    subprocess.run(cmd + ["--out", str(a)], env=env, cwd=ROOT, check=True, capture_output=True)
    assert not (a / "save.request").exists()
    (b / "resume.pt").write_bytes((a / "resume.pt").read_bytes())
    subprocess.run(cmd + ["--out", str(b)], env=env, cwd=ROOT, check=True, capture_output=True)
    assert (b / "resume.loaded.pt").exists() and not (b / "resume.pt").exists()
    rows_b = [json.loads(x) for x in (b / "log.jsonl").read_text().splitlines()]
    assert [x["seg"] for x in rows_b if "seg" in x] == [2, 3, 4]
    assert any(x.get("continued_from_seg") == 1 for x in rows_b)
    fa, fb = torch.load(a / "final.pt", weights_only=False), torch.load(b / "final.pt", weights_only=False)
    for part in ("agent", "critic", "value_head"):
        for k in fa[part]:
            assert torch.equal(fa[part][k], fb[part][k]), (part, k)
    assert json.loads((a / "coverage.json").read_text()) == json.loads((b / "coverage.json").read_text())
