"""Train a small zero- or random-init Qwen3.5 vision tower by column-average next-frame prediction.

    python examples/video_column_pretrain.py --out RUN.jsonl --init zero|random [--no-energy]
        [--data ~/datasets/ucf101/prep_64_10fps --split 1 | --synthetic] [--steps N] [--seconds S]
        [--batch 16] [--length 6] [--lr 1e-3] [--seed 0] [--save RUN.pt]

Every --log-every steps: train loss, per column the prediction error over copy's (below 1 = better than
copy), energy's forced share, and the same on held-out clips (the test split, fixed sample). See
sili_quartz/vision/column_encoder.py and bend_proofs/column_input_prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sili_quartz.energy.energy_scan import paired_backward  # noqa: E402
from sili_quartz.vision.column_encoder import ColumnEncoder, EncoderSpec, clear_energy_logs, column_loss  # noqa: E402
from sili_quartz.vision.video_data import VideoSplit, moving_squares  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", choices=("zero", "random"), required=True)
    ap.add_argument("--no-energy", action="store_true")
    ap.add_argument("--dose", type=float, default=0.33)
    ap.add_argument("--stagger", action="store_true", help="energy states start uniform in [0, 2)")
    ap.add_argument("--wake-resample", action="store_true", help="a fresh random wake sign at every fire")
    ap.add_argument("--wake-per-token", action="store_true",
                    help="the wake gradient divided by the call's token count, as the setpoint error is")
    ap.add_argument("--local-wake", action="store_true",
                    help="the wake gradient on the fired neuron's own input weights only (not backpropagated)")
    ap.add_argument("--energy-sgd", type=float, default=0.0,
                    help="> 0: energy's gradients kept out of Adam's moments and applied after its step as plain "
                         "SGD at this lr (two backwards: task alone, then energy alone); 0: all through Adam")
    ap.add_argument("--energy-backward", choices=("two", "paired"), default="two",
                    help="with --energy-sgd: two backwards (task, then energy) or one with both cotangents")
    ap.add_argument("--no-input-member", dest="input_member", action="store_false",
                    help="the columns are the blocks alone (default: the current frame is one more member of "
                         "every column's average)")
    ap.add_argument("--input-skip", action="store_true",
                    help="the current frame added to every column's average (prediction = copy + average); "
                         "turns the input member off")
    ap.add_argument("--spec", default="{}", help="EncoderSpec overrides, JSON (e.g. a wider model, larger groups)")
    ap.add_argument("--floor", type=float, default=0.1,
                    help="with --weight-from target|input: weight per token = its change over the mean change "
                         "+ floor (eval stats keep 0.1, so runs stay comparable)")
    ap.add_argument("--weight-from", choices=("uniform", "target", "input"), default="uniform",
                    help="uniform: plain squared error (default); target: weight by the change t -> t+1 "
                         "(biased toward change, better readout); input: by the change t-1 -> t")
    ap.add_argument("--energy-parts", default="all",
                    help="energy gradients added in the backward: all, none, or a comma list of sp, wake, kl")
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--length", type=int, default=6, help="frames per clip (temporal - 1 + windows)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-clips", type=int, default=64, help="held-out clips per evaluation (in batches of --batch)")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.input_skip:
        a.input_member = False
    assert a.synthetic != (a.data is not None), "--data or --synthetic"
    assert a.steps or a.seconds, "--steps or --seconds"
    torch.manual_seed(a.seed)
    rng, eval_rng = np.random.default_rng(a.seed), np.random.default_rng(12345)
    spec = EncoderSpec(**json.loads(a.spec))
    spec.check()
    enc = ColumnEncoder(spec, a.init, a.seed, energy=not a.no_energy, dose=a.dose, stagger=a.stagger,
                       local_wake=a.local_wake, wake_resample=a.wake_resample,
                       wake_per_token=a.wake_per_token, input_member=a.input_member,
                       input_skip=a.input_skip).to(a.device)
    if enc.energy is not None and a.energy_sgd > 0 and a.energy_backward == "paired":
        enc.energy.record_injections = True
    if enc.energy is not None and a.energy_parts != "all":
        enc.energy.inject_parts = set() if a.energy_parts == "none" else set(a.energy_parts.split(","))
        assert enc.energy.inject_parts <= {"sp", "wake", "kl"}, a.energy_parts
    params = list(enc.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    if a.synthetic:
        def draw(r, n):
            return moving_squares(n, a.length, spec.frame, r, a.device)
        eval_sets = [draw(eval_rng, a.batch) for _ in range(max(1, a.eval_clips // a.batch))]
    else:
        train = VideoSplit(a.data / f"train{a.split}.u8", a.data / f"train{a.split}.json")
        test = VideoSplit(a.data / f"test{a.split}.u8", a.data / f"test{a.split}.json")

        def draw(r, n):
            return train.sample(n, a.length, r, a.device)
        eval_sets = [test.sample(a.batch, a.length, eval_rng, a.device) for _ in range(max(1, a.eval_clips // a.batch))]
    log = open(a.out, "w")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "spec": vars(spec),
                          "params": sum(p.numel() for p in enc.parameters())}) + "\n")
    t0, step = time.time(), 0
    while (not a.steps or step < a.steps) and (not a.seconds or time.time() - t0 < a.seconds):
        clips = draw(rng, a.batch)
        clear_energy_logs(enc.energy)
        loss, stats = column_loss(enc, clips, floor=a.floor, weight_from=a.weight_from)
        opt.zero_grad(set_to_none=True)
        if a.energy_sgd > 0 and enc.energy is not None and a.energy_backward == "paired":
            task, e_grads = paired_backward(loss, enc.energy, params)
            for p, g in zip(params, task):
                p.grad = g
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            with torch.no_grad():
                for p, g in zip(params, e_grads):
                    if g is not None:
                        p.add_(g, alpha=-a.energy_sgd)
        elif a.energy_sgd > 0 and enc.energy is not None:
            enc.energy.inject = False  # the task's gradient alone: Adam's moments never see energy's
            loss.backward(retain_graph=True)
            task = [p.grad for p in params]
            for p in params:
                p.grad = None
            enc.energy.inject = True
            (loss * 0.0).backward()  # zero task gradient: only energy's injections (setpoint, KL, wake) flow
            e_grads = [p.grad for p in params]
            for p, g in zip(params, task):
                p.grad = g
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            with torch.no_grad():
                for p, g in zip(params, e_grads):
                    if g is not None:
                        p.add_(g, alpha=-a.energy_sgd)
        else:
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0))
            opt.step()
        step += 1
        if step % a.log_every == 0 or step == 1:
            row = {"step": step, "t": round(time.time() - t0, 1), "loss": round(float(loss.detach()), 5), "gn": round(gn, 3),
                   **{k: round(v, 4) for k, v in stats.items()}}
            if enc.energy is not None:
                row["forced"] = round(float(enc.energy.forced_share()), 4)
            enc.eval()
            with torch.no_grad():
                if enc.energy is not None:
                    enc.energy.adapt_rates = False
                    enc.energy.enabled = False
                parts = [column_loss(enc, ec)[1] for ec in eval_sets]
                ev = {k: sum(p[k] for p in parts) / len(parts) for k in parts[0]}
                if enc.energy is not None:
                    enc.energy.adapt_rates = True
                    enc.energy.enabled = True
            enc.train()
            row.update({f"eval_{k}": round(v, 4) for k, v in ev.items()})
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
            if not np.isfinite(float(loss)):
                break
    if a.save:
        torch.save({"spec": vars(spec), "init": a.init, "energy": not a.no_energy, "input_member": a.input_member, "input_skip": a.input_skip,
                    "state": enc.model.state_dict(),
                    "step": step}, a.save)


if __name__ == "__main__":
    main()
