"""Train a small zero- or random-init Qwen3.5 vision tower by column-average next-frame prediction.

    python examples/video_column_pretrain.py --out RUN.jsonl --init zero|random [--no-energy]
        [--data ~/datasets/ucf101/prep_64_10fps --split 1 | --synthetic] [--steps N] [--seconds S]
        [--batch 4] [--length 6] [--lr 3e-4] [--seed 0] [--save RUN.pt] [--silent]

Defaults are the chosen recipe (user, 2026-12-22; docs/results/2026-12-22-merged-token-information.md):
block columns + input member, uniform loss, energy target "predict" outside Adam (--energy-sgd 3e-3),
pixels in [0, 1], lr 3e-4; then examples/merger_pretrain.py (JEPA + VICReg merger) on the checkpoint.

A displayarray window (moderngl branch: pip install "git+https://github.com/SimLeek/displayarray@moderngl")
streams every training prediction (StreamDisplay): each step's clips as a grid, one cell per clip, all
playing their scored windows in frame order, spread evenly until the next step's arrive. Each cell, left to
right: the current frame (copy's prediction), the actual next frame, the next frame pooled as the block
columns predict it, then each column's prediction (block chunks, then the merger). --silent: no window (e.g.
for timing). Every run streams to one shared window, each under its run's name (press p there to pack
them; --own-window for a window of its own); it closes 30 s after the last run ends. Closing the window
keeps training.

The predictions are shown as single neurons (--show-averages: the averaged values): each column's tile is a
2 x 2 grid of full images (4 x 4 with --column-from mlp), one per neuron of each value's group (neuron 0
top left, then row by row), each
neuron averaged across the chunk's blocks with the input member; the four images' mean is the average.

Every --log-every steps: train loss, per column the prediction error over copy's (below 1 = better than
copy), energy's forced share, and the same on held-out clips (the test split, fixed sample). See
sili_quartz/vision/column_encoder.py and bend_proofs/column_input_prediction.

--pixels unit: pixel values in [0, 1] (light, never negative) instead of [-1, 1], for the input, the targets
and copy alike (e.g. with --column-from mlp, whose GELU units can't go much below 0).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sili_quartz.energy.energy_scan import paired_backward  # noqa: E402
from sili_quartz.vision.column_encoder import (ColumnEncoder, EncoderSpec, clear_energy_logs, column_loss,  # noqa: E402
                                               patch_targets, tokens_to_image)
from sili_quartz.vision.video_data import VideoSplit, moving_squares  # noqa: E402


EVAL_BATCH = 16


def grid_layout(n: int, cell_h: int, cell_w: int, aspect: float, gap: int = 2) -> tuple[int, int]:
    """(rows, clips per row) for n equal cells in order, row by row (a display layout; the model is not
    touched): the shape closest to `aspect` (width / height, e.g. the window's), ties to fewer empty cells.
    Native size: too large a grid is scrolled in the window."""
    best = None
    for per_row in range(1, n + 1):
        rows = math.ceil(n / per_row)
        h, w = rows * (cell_h + gap) - gap, per_row * (cell_w + gap) - gap
        key = (abs(math.log((w / h) / aspect)), rows * per_row - n)
        if best is None or key < best[0]:
            best = (key, rows, per_row)
    return best[1], best[2]


def neuron_mosaic(neurons, spec: EncoderSpec, region: int) -> torch.Tensor:
    """A column's single neurons as images: (N * tokens, values, group) -> (N, 3, 2 h, 2 w), one full image per
    neuron of each value's group (the image tokens_to_image makes from that neuron alone), in a 2 x 2 grid:
    neuron 0 top left, 1 top right, 2 bottom left, 3 bottom right. Same size as the average's tile, in its place."""
    g = neurons.shape[-1]
    k = math.isqrt(g)
    assert k * k == g, f"a square group is needed for the mosaic, got {g}"
    imgs = torch.stack([tokens_to_image(neurons[..., i], spec, region) for i in range(g)], -1)  # (N, 3, h, w, g)
    n, c, h, w = imgs.shape[:4]
    return imgs.reshape(n, c, h, w, k, k).permute(0, 1, 4, 2, 5, 3).reshape(n, c, k * h, k * w)


def prediction_panels(clips, keep, spec: EncoderSpec, regions: list[int], aspect: float = 16 / 9,
                      unit: bool = False) -> np.ndarray:
    """The step's scored windows in frame order, one grid image each: every clip trained on in the step is one
    cell (a row of tiles, see the module docstring), all clips playing together. (scored windows, height,
    width, 3) uint8 BGR (OpenCV's order, which displayarray shows); each tile frame x frame (pooled predictions
    repeated to full size; zoom in the window). Clips per row: the grid shape closest to `aspect` (width /
    height), always at native size."""
    s = spec
    b, n = keep[0].shape[:2]
    cur = clips[:, s.temporal - 1:s.temporal - 1 + n].reshape(b * n, 3, s.frame, s.frame)
    nxt = clips[:, s.temporal:s.temporal + n].reshape(b * n, 3, s.frame, s.frame)
    tiles = [cur, nxt, tokens_to_image(patch_targets(nxt, s, s.patch), s, s.patch)]
    if keep[0].dim() == 5:  # single neurons (tokens per window, values, group): the 2 x 2 mosaic per value
        tiles += [neuron_mosaic(k.reshape(-1, s.values, k.shape[-1]), s, r) for k, r in zip(keep, regions)]
    else:
        tiles += [tokens_to_image(k.reshape(-1, s.values), s, r) for k, r in zip(keep, regions)]
    gap = torch.zeros(b * n, 3, s.frame, 2, device=clips.device)
    row = []
    for t in tiles:
        row += [F.interpolate(t.float(), size=(s.frame, s.frame), mode="nearest"), gap]
    panel = torch.cat(row[:-1], -1)  # (b * n, 3, frame, width): clip-major, then window
    # grid: cols x rows cells, a 2-pixel gap right of and below each cell (dropped at the outer edge)
    h, w = panel.shape[-2:]
    rows, cols = grid_layout(b, h, w, aspect)
    cells = F.pad(panel.reshape(b, n, 3, h, w), (0, 2, 0, 2))
    cells = torch.cat([cells, cells.new_zeros(rows * cols - b, *cells.shape[1:])])
    grid = cells.reshape(rows, cols, n, 3, h + 2, w + 2).permute(2, 3, 0, 4, 1, 5)
    grid = grid.reshape(n, 3, rows * (h + 2), cols * (w + 2))[:, :, :-2, :-2]
    img = (grid.clamp(0, 1) * 255 if unit else (grid.clamp(-1, 1) + 1) * 127.5).round().byte()
    return img.flip(1).permute(0, 2, 3, 1).contiguous().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", choices=("zero", "random"), required=True)
    ap.add_argument("--no-energy", action="store_true")
    ap.add_argument("--dose", type=float, default=0.33)
    ap.add_argument("--stagger", action="store_true", help="energy states start uniform in [0, 2)")
    ap.add_argument("--fixed-wake-signs", dest="wake_resample", action="store_false",
                    help="one wake sign per neuron for the whole run (default: a fresh random sign at every fire)")
    ap.add_argument("--wake-per-entry", dest="wake_per_token", action="store_false",
                    help="the wake gradient per entry (default: divided by the call's token count, as the "
                         "setpoint error is)")
    ap.add_argument("--local-wake", action="store_true",
                    help="the wake gradient on the fired neuron's own input weights only (not backpropagated)")
    ap.add_argument("--energy-sgd", type=float, default=3e-3,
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
    ap.add_argument("--column-from", choices=("blocks", "mlp"), default="blocks",
                    help="block columns average the block outputs (residual stream) or the MLP hidden units "
                         "after the GELU")
    ap.add_argument("--energy-target", choices=("none", "copy", "predict"), default="predict",
                    help="with --pixels unit (default predict; none with --no-energy): energy drives each block MLP neuron toward its "
                         "value's current input (copy), or pays for its firing when the next input arrives "
                         "(predict); none: the usual self-set setpoints")
    ap.add_argument("--no-task-loss", action="store_true",
                    help="train on energy alone (its setpoint, wake and KL gradients): no prediction backprop. "
                         "With --energy-sgd > 0 they step outside Adam at that rate (as with the task), else "
                         "through Adam. The column loss is still measured")
    ap.add_argument("--pixels", choices=("signed", "unit"), default="unit",
                    help="pixel values in [-1, 1] or [0, 1] (input, targets and copy alike)")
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
    ap.add_argument("--batch", type=int, default=4,
                    help="clips per step (4: about the readout of 16 at the same wall time, closer to real time; "
                         "docs/results/2026-12-21-column-encoder.md)")
    ap.add_argument("--length", type=int, default=6, help="frames per clip (temporal - 1 + windows)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-clips", type=int, default=64,
                    help="held-out clips per evaluation, drawn in batches of 16 whatever --batch (the same clips "
                         "for every batch size)")
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--save-at", default="",
                    help="also save at these steps, comma-separated, next to --save as STEM_stepN.pt (e.g. to "
                         "compare with a shorter run)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--old-gpu", choices=("auto", "on", "off"), default="auto",
                    help="on: the older-GPU paths (attention in one sdpa call for all images, the patch "
                         "embedding as a linear layer); off: transformers' own versions (preferred on newer "
                         "GPUs); auto: on below compute capability 8.0 (e.g. the P40)")
    ap.add_argument("--silent", action="store_true", help="no prediction window")
    ap.add_argument("--own-window", action="store_true",
                    help="this run's own window instead of the one shared by every run on the machine")
    ap.add_argument("--show-every", type=int, default=1, help="steps between batches sent to the window")
    ap.add_argument("--show-averages", action="store_true",
                    help="the window shows each column's averaged values (default: its single neurons, a 2 x 2 "
                         "grid of full images, one per neuron of each value's group)")
    ap.add_argument("--show-aspect", type=float, default=16 / 9,
                    help="width / height the streamed grid's layout (clips per row) aims for; always native size")
    a = ap.parse_args()
    if a.input_skip:
        a.input_member = False
    assert a.synthetic != (a.data is not None), "--data or --synthetic"
    assert a.steps or a.seconds, "--steps or --seconds"
    torch.manual_seed(a.seed)
    rng, eval_rng = np.random.default_rng(a.seed), np.random.default_rng(12345)
    if a.old_gpu == "auto":
        old = a.device.startswith("cuda") and torch.cuda.get_device_capability(a.device) < (8, 0)
        a.old_gpu = "on" if old else "off"
    spec = EncoderSpec(**json.loads(a.spec))
    spec.check()
    if a.no_energy:
        a.energy_target = "none"
    assert a.energy_target == "none" or a.pixels == "unit", \
        "--energy-target asks for activity = pixel: --pixels unit, or --energy-target none"
    assert not a.no_task_loss or not a.no_energy, "--no-task-loss trains on energy alone"
    enc = ColumnEncoder(spec, a.init, a.seed, energy=not a.no_energy, dose=a.dose, stagger=a.stagger,
                       local_wake=a.local_wake, wake_resample=a.wake_resample,
                       wake_per_token=a.wake_per_token, input_member=a.input_member,
                       input_skip=a.input_skip, attention="one_call" if a.old_gpu == "on" else "per_image",
                       patch_embed="linear" if a.old_gpu == "on" else "conv",
                       column_from=a.column_from, energy_target=a.energy_target).to(a.device)
    if enc.energy is not None and a.energy_sgd > 0 and a.energy_backward == "paired":
        enc.energy.record_injections = True
    if enc.energy is not None and a.energy_parts != "all":
        enc.energy.inject_parts = set() if a.energy_parts == "none" else set(a.energy_parts.split(","))
        assert enc.energy.inject_parts <= {"sp", "wake", "kl"}, a.energy_parts
    params = list(enc.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    def px(x):  # the data comes in [-1, 1]
        return (x + 1) / 2 if a.pixels == "unit" else x
    if a.synthetic:
        def draw(r, n):
            return px(moving_squares(n, a.length, spec.frame, r, a.device))
        eval_sets = [draw(eval_rng, EVAL_BATCH) for _ in range(max(1, a.eval_clips // EVAL_BATCH))]
    else:
        train = VideoSplit(a.data / f"train{a.split}.u8", a.data / f"train{a.split}.json")
        test = VideoSplit(a.data / f"test{a.split}.u8", a.data / f"test{a.split}.json")

        def draw(r, n):
            return px(train.sample(n, a.length, r, a.device))
        eval_sets = [px(test.sample(EVAL_BATCH, a.length, eval_rng, a.device))
                     for _ in range(max(1, a.eval_clips // EVAL_BATCH))]
    log = open(a.out, "w")
    log.write(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "spec": vars(spec),
                          "params": sum(p.numel() for p in enc.parameters())}) + "\n")
    shown = None
    if not a.silent:
        from displayarray import StreamDisplay  # moderngl branch; needs a display (pass --silent without one)
        # one window shared by every run on the machine (press p there to pack them), the stream named after
        # the run; --own-window: this run's own window. A displayarray without shared windows: its own window
        try:
            shown = StreamDisplay(a.out.stem, shared=not a.own_window)
        except TypeError:
            shown = StreamDisplay(a.out.stem)
    def save(path: Path) -> None:
        torch.save({"spec": vars(spec), "init": a.init, "energy": not a.no_energy, "input_member": a.input_member,
                    "input_skip": a.input_skip, "column_from": a.column_from, "pixels": a.pixels,
                    "energy_target": a.energy_target, "no_task_loss": a.no_task_loss,
                    "state": enc.model.state_dict(), "step": step}, path)

    save_at = {int(x) for x in a.save_at.split(",") if x}
    assert not save_at or a.save, "--save-at needs --save"
    t0, step = time.time(), 0
    while (not a.steps or step < a.steps) and (not a.seconds or time.time() - t0 < a.seconds):
        clips = draw(rng, a.batch)
        clear_energy_logs(enc.energy)
        keep = [] if not a.silent and step % a.show_every == 0 else None
        enc.keep_neurons = keep is not None and not a.show_averages
        loss, stats = column_loss(enc, clips, floor=a.floor, weight_from=a.weight_from, keep=keep)
        if keep is not None and not shown.exited():
            if not a.show_averages:  # the same windows' single neurons (enc.keep_neurons)
                n_used = keep[0].shape[1]
                keep = [nr.reshape(k.shape[0], n_used + 1, k.shape[2], *nr.shape[1:])[:, :n_used]
                        for nr, k in zip(enc.neurons, keep)]
            shown.send(prediction_panels(clips, keep, spec, enc.regions, aspect=a.show_aspect,
                                             unit=a.pixels == "unit"))
        # local wake (--local-wake): the wake gradient on each fired neuron's own fc1 only, energy's like the rest
        local = (enc.energy.local_wake_grads(params) if enc.energy is not None and enc.energy.wake_local
                 else [None] * len(params))
        opt.zero_grad(set_to_none=True)
        if a.no_task_loss:
            (loss * 0.0).backward()  # energy's injections alone (setpoint, wake, KL)
            for p, g in zip(params, local):
                if g is not None:
                    p.grad = g if p.grad is None else p.grad + g
            if a.energy_sgd > 0:  # plain steps outside Adam, as energy's part of the other paths
                gn = float(torch.linalg.vector_norm(torch.stack(
                    [p.grad.norm() for p in params if p.grad is not None])))
                with torch.no_grad():
                    for p in params:
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-a.energy_sgd)
            else:
                gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
        elif a.energy_sgd > 0 and enc.energy is not None and a.energy_backward == "paired":
            task, e_grads = paired_backward(loss, enc.energy, params)
            e_grads = _add(e_grads, local)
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
            e_grads = _add([p.grad for p in params], local)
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
            for p, g in zip(params, local):
                if g is not None:
                    p.grad = g if p.grad is None else p.grad + g
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
        step += 1
        if step in save_at:
            save(a.save.with_name(f"{a.save.stem}_step{step}.pt"))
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
    if shown is not None:
        shown.end()
    if a.save:
        save(a.save)


def _add(grads: list, more: list) -> list:
    return [g if m is None else (m if g is None else g + m) for g, m in zip(grads, more)]


if __name__ == "__main__":
    main()
