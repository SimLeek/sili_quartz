"""Online trainer for the live GameScaling actor: one turn per step, from the actor's own stream.

Runs beside `gamescaling_actor.py --replay-dir RUN/replay --lora-sync --weight-return ...` on another GPU (the
P40, fp32). It carries the actor's stream itself (from the actor's stream snapshots), and each step trains turn
t when turn t+1 arrives: t's forward with the graph, t+1's without (the next frame, energy and value are t's
targets), one backward and one optimizer step, then the LoRA adapters go to the actor (sili_quartz/rl/lora_sync.py)
and the actor's played weights come back as the base under them.

    loss = w_pg * PPO clipped surrogate on turn t's sampled action tokens (ratio to the actor's sampling log-prob)
         + w_health * lambda * relu(floor - PR) / floor          (PR of the centre block; a dual sets lambda)
         + the critic's TD loss
         [+ the next-input predictor, with its own step (--lr-tether): query slots after each action predict the
          next frame's input at each 2 x 2 cell, from the first chunk's columns, raw, relative to copy]
         [+ energy's setpoint error and KLs, injected as gradients at each energy site]

    reward (--reward, each standardized by its own running statistics, then summed):
      energy    the reduction of the energy neurons' mean distance from their setpoints (middle layers weighted)
      episodic  novelty of layer --novelty-layer's frame representation against a rolling memory
      progress  learning progress of a self-predictor (bend_proofs/learning_progress)
      noop_dev  the effect reward: 0.5 sum (T - P_idle)^2 / v on the credited frame, P_idle the slots'
                prediction had the action been idle, v their running per-cell residual variance
    The critic (WarmCritic, one head) steers only once it beats the plain baseline; frustration (its advantage's
    10-step average below -0.69 while it predicts) is written to RUN/drive.json for the actor's twitches.

The setup of ENL33FN / EFX_ctl (docs/results/2026-12-20-energy-actor-combos.md); the defaults are its flags.
Every other option (window replay, MI arms, other tethers, rewards, critics, drive signals) is in
history/examples/gamescaling_trainer_2026-12-20.py; older ones in gamescaling_trainer_8de9fdc.py.

    python examples/gamescaling_trainer.py --run ~/runs/t_X --seconds 7200 \
        --energy-calibration energy_calibration_base.json --energy-rates energy_rates_base.pt
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import time
from pathlib import Path

import torch
from PIL import Image

from sili_quartz.energy.controllers import ProgressMeter
from sili_quartz.energy.energy import PRECISION_DEFAULT, REACTIVITY_DEFAULT, REACTIVITY_MAX
from sili_quartz.rl.actor_objective import (
    Dual, EpisodicNovelty, PerTokenTether, RewardMix, SelfPredictor, apply_calibration, apply_rates, energy_drive,
    image_runs, make_energy, participation_ratio, energy_reward_layer_weights,
)
from sili_quartz.rl.continual import (
    ContinualLoRA, direct_params, held_graph, load_checkpoint, reset_adam_state, sync_tensors, target_linears,
)
from sili_quartz.rl.critic import WarmCritic
from sili_quartz.rl.lora_sync import LoraPublisher, WeightReturn, lora_sync_dir
from sili_quartz.rl.step_meter import StepMeter, energy_site_producers
from sili_quartz.streaming.gamescaling import (
    ACTION_END, MINECRAFT_KEYS, MINECRAFT_RULES, NOOP_TEXT, PREFILL_DIRECT, THINK_AFTER_END, THINK_CLOSE, THINK_OPEN,
    USER_TEXT, ActionGrammar, action_prefix_state, action_vocab, build_system_prompt, masked_log_probs,
    reasoning_probe,
)
from sili_quartz.streaming.query_slots import QuerySlots, merged_grid, pool_cells
from sili_quartz.streaming.stream_state import continue_snapshot, owed_after, stream_window, turn_text

THINK_ID, NEWLINE_ID = 248068, 198  # "<think>", "\n" (GameScaling / Qwen3.5 tokenizer)

CENTRE = 13  # hidden_states index = layer index + 1: the health (PR) block


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def assistant_content(row: dict) -> str:
    raw = row.get("raw") or ""
    if row.get("parsed") and raw.rstrip().endswith(ACTION_END):
        if row.get("think_text"):  # a short thought (ends with the action tag); the template keeps it verbatim
            return "<think>\n" + row["think_text"] + raw
        return "<|action_start|" + raw
    return NOOP_TEXT


def thought_positions(ids: list[int], turn: dict, thought: list[int]) -> list[int] | None:
    """Positions of a turn's thought tokens in the re-rendered window: right
    after the last "<think>" "\n" before the turn's action. None if the
    re-tokenized thought differs from what the actor sampled."""
    if not thought:
        return None
    a0 = turn["action"][0]
    starts = [j for j in range(turn["state"], a0) if ids[j] == THINK_ID and ids[j + 1] == NEWLINE_ID]
    if not starts:
        return None
    first = starts[-1] + 2
    pos = list(range(first, first + len(thought)))
    return pos if pos[-1] < a0 and [ids[q] for q in pos] == list(thought) else None


def turn_mask(grammar, tgt: list[int]):
    """The grammar mask at each position of one turn's action tokens (tgt:
    their action-vocab indices, -1 outside it), as the actor applied it;
    positions after the action closed (the filled-in end tag) are unmasked."""
    import torch

    rows, gtext = [], ""
    for j, i in enumerate(tgt):
        if action_prefix_state(gtext) == "done":
            rows.append([True] * len(grammar.strings))
        else:
            rows.append(grammar.allowed(gtext, j))
        gtext += grammar.strings[i] if i >= 0 else ""
    return torch.tensor(rows, dtype=torch.bool)


def read_rows(log: Path, replay: Path) -> list[dict]:
    rows = []
    if not log.exists():
        return rows  # the actor has not logged its first decision yet
    with open(log) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break  # a line still being written
            if (replay / f"{r['n']:06d}.jpg").exists():
                rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dose", type=float, default=0.33, help="energy dose in training (0 = off)")
    ap.add_argument("--actor-dose", type=float, default=1.0,
                    help="dose written for the actor (RUN/dose.json) at each merge")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5, help="LoRA adapters")
    ap.add_argument("--lr-direct", type=float, default=1e-5, help="norms, gates, biases, ... (not the vision tower)")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient norm clip")
    ap.add_argument("--ppo-eps", type=float, default=0.2, help="PPO ratio clip")
    ap.add_argument("--w-pg", type=float, default=1.0)
    ap.add_argument("--w-health", type=float, default=1.0)
    ap.add_argument("--w-tether", type=float, default=1.0)
    ap.add_argument("--checkpoint-every", type=float, default=1800.0, help="seconds between full checkpoints")
    ap.add_argument("--credit-lag", type=int, default=1,
                    help="train turn t's action on the reward and critic transition t+K -> t+K+1. The actor is "
                         "pipelined: frame t+1 is captured before action t has played out, so the first frame "
                         "action t can change is t+2 (K = 1). Holds K more turns' graphs between steps")
    ap.add_argument("--energy-calibration", type=Path, required=True,
                    help="history/tools/energy_calibrate.py output: per-site drive multiplier, decay divisor and cost "
                         "multiplier, and the site means they were measured against (actor and trainer must match)")
    ap.add_argument("--energy-rates", type=Path, default=None,
                    help="per-neuron setpoints (history/tools/energy_calibrate.py --rates-out): each neuron is held to its "
                         "own long-run rate instead of its site's (actor and trainer must match)")
    ap.add_argument("--rate-floor", type=float, default=0.001,
                    help="with --energy-rates: lowest own rate (a quantile level with --rate-quantiles)")
    ap.add_argument("--rate-ceiling", type=float, default=0.999,
                    help="with --energy-rates: highest own rate (a quantile level with --rate-quantiles)")
    ap.add_argument("--rate-quantiles", action=argparse.BooleanOptionalAction, default=True,
                    help="--rate-floor and --rate-ceiling are quantile levels of each site's own rates, not rates")
    ap.add_argument("--query-pool", type=int, default=None,
                    help="cell size of the query slots (sili_quartz/streaming/query_slots.py). Default: the "
                         "actor's (its rows log query_pool), so the trainer's stream matches the one it played")
    ap.add_argument("--energy-reactivity", type=float, default=REACTIVITY_DEFAULT,
                    help="energy's setpoint error, per token (energy.REACTIVITY_DEFAULT): each energy neuron's "
                         "|activation| gets gradient toward keeping its energy at the setpoint. 0 = off")
    ap.add_argument("--energy-reactivity-limit", type=float, default=REACTIVITY_MAX,
                    help="raise if --energy-reactivity exceeds this (0 = no limit)")
    ap.add_argument("--energy-precision", type=float, default=PRECISION_DEFAULT,
                    help="weight of both energy KLs (population and per-unit, energy.PRECISION_DEFAULT). 0 = off")
    ap.add_argument("--energy-unit-precision", type=float, default=None,
                    help="weight of the per-unit KL alone (default: --energy-precision)")
    ap.add_argument("--energy-wake", type=float, default=1e-2,
                    help="energy's wake gradient (energy.WAKE_GRADIENT) for forced-fired neurons; 0 = off")
    ap.add_argument("--step-trust", type=float, default=0.0,
                    help="trust region on each energy site's step, x its spread (|dz| / std z); 0 = measure only")
    ap.add_argument("--lr-tether", type=float, default=1e-4,
                    help="the next-input predictor's own step over the same adapters (direct params at lr/5): "
                         "lr * g / (max(sqrt(v), |g|) + eps), v the policy optimizer's second moment (no new state)")
    ap.add_argument("--tether-chunk", type=int, default=4, help="layers per chunk of the next-input predictor")
    ap.add_argument("--tether-chunks", type=int, default=1, help="chunks tethered, from the input side")
    ap.add_argument("--reward", default="energy,episodic,progress,noop_dev",
                    help="comma-separated subset of energy, episodic, progress, noop_dev")
    ap.add_argument("--novelty-layer", type=int, default=12,
                    help="the episodic reward's frame representation: this layer's state over the frame's image tokens")
    ap.add_argument("--critic-gamma", type=float, default=0.9)
    ap.add_argument("--init", type=Path, default=None,
                    help="start from a trainer checkpoint; the actor needs the same --init")
    ap.add_argument("--merge-every", type=int, default=40,
                    help="steps between LoRA merges (each resets the adapters' Adam state)")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-every", type=float, default=300.0,
                    help="seconds between reasoning probes of the trained weights (0 = off)")
    ap.add_argument("--probe-samples", type=int, default=6)
    a = ap.parse_args()
    drives_set = set(a.reward.split(","))
    assert drives_set <= {"energy", "episodic", "progress", "noop_dev"}, f"unknown --reward {a.reward}"

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    run, replay = a.run, a.run / "replay"
    log_path = run / "trainer.jsonl"
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device)
    if a.init is not None:
        print(json.dumps({"init": str(a.init), "tensors": load_checkpoint(model, a.init)}), flush=True)
    model.requires_grad_(False)
    # the token embeddings' outputs require grad, so the backward reaches the input energy sites (the trainer
    # got this as a side effect of gradient checkpointing on, then off, until 2026-12-20)
    model.enable_input_require_grads()
    model.train()
    vocab = torch.tensor(action_vocab(tok), device=a.device)
    vocab_index = torch.full((len(tok),), -1, dtype=torch.long, device=a.device)
    vocab_index[vocab] = torch.arange(len(vocab), device=a.device)
    grammar = ActionGrammar(tok, vocab.tolist())
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)

    # no adapters or direct updates in the vision tower: the image embeddings (the next-input target) stay
    # fixed, so the predictor cannot make frames predictable by making them all look alike
    linears = {n: m for n, m in target_linears(model).items() if not n.startswith("model.visual.")}
    lora = ContinualLoRA(linears, rank=a.rank, seed=a.seed)
    direct = {n: p for n, p in direct_params(model, linears).items() if not n.startswith("model.visual.")}
    for p in direct.values():
        p.requires_grad_(True)
    n_layers = len(model.model.language_model.layers)
    # 1x1 x depth columns, raw; copy's error (the loss's unit) pooled over the last 5 scored turns
    tether = PerTokenTether(n_layers, chunk=a.tether_chunk, n_tethered=a.tether_chunks, weight="change",
                            col_size=1, d_model=model.config.text_config.hidden_size, seed=a.seed,
                            norm="none", scale_calls=5).to(a.device)
    mix = RewardMix()
    episodic = EpisodicNovelty() if "episodic" in drives_set else None
    selfpred = progress_meter = None
    if "progress" in drives_set:
        selfpred = SelfPredictor(model.config.text_config.hidden_size, n_layers, seed=a.seed).to(a.device)
        progress_meter = ProgressMeter(windows=(int(round(1.0 / (1.0 - a.critic_gamma))),))
    image_token = model.config.image_token_id
    # warm-up, kept best version, blended in by explained variance
    critic = WarmCritic(model.config.text_config.hidden_size, ["energy"], a.critic_gamma).to(a.device)
    opt = torch.optim.AdamW([
        {"params": list(lora.parameters()), "lr": a.lr},
        {"params": list(direct.values()), "lr": a.lr_direct, "weight_decay": 0.0},
        {"params": list(tether.parameters()) + list(critic.parameters()), "lr": 1e-3},
    ])
    tether_params = list(lora.parameters()) + list(direct.values())
    tether_lr = {id(p): a.lr_tether for p in lora.parameters()} | {id(p): a.lr_tether / 5 for p in direct.values()}
    synced_tensors = sync_tensors(linears, direct)  # what checkpoints hold: the merged weights + direct params
    dual = Dual()

    # wait for the actor's first decisions
    while len(read_rows(run / "actor.jsonl", replay)) < 7:
        time.sleep(2)
    q_pool = a.query_pool if a.query_pool is not None else int(read_rows(run / "actor.jsonl", replay)[-1].get("query_pool", 0))
    assert q_pool, "the actor ran without query slots (--query-pool): the next-input predictor reads them"
    query = QuerySlots(model, tok, q_pool)
    cal = json.loads(a.energy_calibration.read_text())
    mlp_means, attn_means, io_means = cal["means"]["mlp"], cal["means"]["attn"], cal["means"]["io"]
    if "energy" in drives_set:
        assert a.dose > 0, "--reward energy needs --dose > 0"
    # energy on every MLP and attention output and on the input neurons (token embeddings, vision merger);
    # none on the action choice (the actor's --energy-io-side in)
    energy = make_energy(model, mlp_means, attn_means, io_means=io_means, n_choice=0, col=0)
    assert len(energy.sites) >= 2 * len(mlp_means) + 2, "no input-site energy was built (no input means)"
    apply_calibration(energy, cal)
    if a.energy_rates is not None:
        clipped = apply_rates(energy, torch.load(a.energy_rates), a.rate_floor, a.rate_ceiling, a.rate_quantiles)
        print(json.dumps({"energy_rates": str(a.energy_rates), "clipped_share": clipped}), flush=True)
    print(json.dumps({"energy_calibration": str(a.energy_calibration),
                      "in_band_after": [s_["in_band_after"] for s_ in cal["sites"]]}), flush=True)
    energy.reactivity = a.energy_reactivity
    energy.reactivity_limit = a.energy_reactivity_limit or None
    energy.precision = a.energy_precision
    energy.unit_precision = a.energy_unit_precision
    meter = StepMeter(energy_site_producers(model, lora, len(energy.sites)), lora, trust=a.step_trust or None)
    energy.wake_gradient = a.energy_wake
    site_w = None  # per-site weights of the setpoint-distance reward
    if "energy" in drives_set:
        energy.trace_mode = "setpoint"
        site_w = energy_reward_layer_weights(len(mlp_means), "middle")
        energy.trace_sites = set(site_w)
    step, t_start = 0, time.time()
    last_ckpt = t_start
    last_probe = 0.0
    publisher = LoraPublisher(lora, direct, lora_sync_dir(run.name))
    publisher.publish()  # epoch 0, the starting adapters
    returner = WeightReturn(lora, publisher, lora_sync_dir(run.name))

    def apply_update(loss, loss_t) -> tuple[float, float | None]:
        """The policy loss through opt; the tether loss (None on a turn without a prediction) as its own
        gradient at the same weights, stepped with the policy optimizer's second moment."""
        opt.zero_grad(set_to_none=True)
        meter.before_update()
        if loss_t is None:
            if not loss.requires_grad:
                return 0.0, None
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], a.clip))
            opt.step()
            return grad_norm, None
        energy.inject = False  # energy's gradients go in once, with the policy's backward below
        try:
            g_t = torch.autograd.grad(loss_t, tether_params, retain_graph=loss.requires_grad, allow_unused=True)
        finally:
            energy.inject = True
        grad_norm = 0.0
        if loss.requires_grad:
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], a.clip))
            opt.step()
        for p in tether_params:
            p.grad = None
        for p, g in zip(tether_params, g_t):
            p.grad = g
        grad_norm_t = float(torch.nn.utils.clip_grad_norm_(tether_params, a.clip))
        with torch.no_grad():
            beta2 = opt.param_groups[0]["betas"][1]
            for p in tether_params:
                if p.grad is None:
                    continue
                st = opt.state.get(p, {})
                v = st.get("exp_avg_sq")
                # never below the tether gradient's own size: where the policy's second moment is ~0 (no
                # policy gradient yet) the step would explode; this caps each element's step at lr (a sign step)
                if v is None:
                    denom = p.grad.abs() + 1e-8
                else:
                    denom = torch.maximum((v / (1 - beta2 ** float(st["step"]))).sqrt(), p.grad.abs()) + 1e-8
                p.add_(p.grad / denom, alpha=-tether_lr[id(p)])
                p.grad = None
        return grad_norm, grad_norm_t

    def finish_step() -> tuple[str, dict]:
        """After a step: weight return, publish (and merge every --merge-every steps), checkpoint."""
        nonlocal last_ckpt
        ret = returner.apply()  # between steps: the base = the actor's weights
        # every step: the adapters as they are now (before a merge: also that epoch's final adapters)
        publisher.publish(final=step % a.merge_every == 0)
        synced = f"lora_{publisher.seq}"
        if step % a.merge_every == 0:
            lora.merge()
            reset_adam_state(opt, list(lora.parameters()))
            publisher.publish()  # the new epoch: B = 0, A redrawn
            synced = f"lora_{publisher.seq}"
            write_atomic(run / "dose.json", json.dumps({"dose": a.actor_dose, "step": step}))
        if time.time() - last_ckpt > a.checkpoint_every:
            last_ckpt = time.time()
            ck = run / "checkpoints"
            ck.mkdir(exist_ok=True)
            torch.save({n: t.detach().cpu().half() for n, t in synced_tensors.items()}, ck / f"step_{step:06d}.pt")  # cast on the CPU, not the P40
        return synced, ret

    def probe() -> None:
        """What the model being trained thinks on the newest frame (evaluation only; RUN/probes.jsonl)."""
        rows_ = read_rows(run / "actor.jsonl", replay)[-6:]
        if len(rows_) < 6:
            return
        frame = Image.open(replay / f"{rows_[-1]['n']:06d}.jpg").convert("RGB")
        energy.enabled = a.dose > 0
        energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
        for k in range(a.probe_samples):
            res = reasoning_probe(model, proc, system, frame)
            with open(run / "probes.jsonl", "a") as fh:
                fh.write(json.dumps({"t": round(time.time(), 1), "step": step, "decision": rows_[-1]["n"],
                                     "sample": k, "dose": a.dose, **res}) + "\n")

    print(json.dumps({"dose": a.dose, "lora_params": sum(p.numel() for p in lora.parameters()),
                      "direct_params": sum(p.numel() for p in direct.values())}), flush=True)

    # One turn per step, from the learner's own carried stream state. Each step runs turn t+1's forward with
    # the graph: detached, its frame is the target of turn t's prediction, its energy gives t's reward and its
    # state the critic's next value; then turn t's backward and one optimizer step. Turn t+1's graph is held
    # and becomes the next step's turn t, so each turn is forwarded once. Its saved tensors go through
    # saved-tensor hooks (held_graph), which skip autograd's version check: the optimizer step, weight return
    # and the step meter's trust scaling change the weights in place while it is held, so its gradient is one
    # update stale. A merge folds the adapters into the base and resets them, so a graph held across one is
    # dropped and that turn forwarded again (1 turn in --merge-every); so is a graph held across a jump. When
    # an actor snapshot newer than the learner's turn exists, the learner fell behind and jumps to it.
    # --credit-lag K: turn t's action is credited with the reward and critic transition t+K -> t+K+1, so turns
    # t+1 .. t+K+1 are forwarded and held; a turn's graph is then held K + 1 steps and its gradient K + 1
    # updates stale.
    enc_ = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
    think_ids_ = {"open": enc_(THINK_OPEN), "close": enc_(THINK_CLOSE), "after_end": enc_(THINK_AFTER_END),
                  "end": tok.convert_tokens_to_ids("</think>")}
    frame_of = lambda n: Image.open(replay / f"{n:06d}.jpg").convert("RGB")  # noqa: E731
    snap, base_text, jumps = None, None, 0

    def grid_of_frame(img) -> list[int]:
        return proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()

    @torch.no_grad()
    def slot_source(img, grid) -> torch.Tensor:  # a frame's pooled input, what the next turn's slots read
        pv = proc.image_processor(images=[img], return_tensors="pt")["pixel_values"].to(a.device)
        feats = model.model.get_image_features(pv, torch.tensor([grid], device=a.device)).pooler_output[0]
        return pool_cells(feats.float(), *merged_grid(grid), query.k)

    def jump(by_n: dict) -> dict | None:
        """The newest actor snapshot newer than the learner's turn whose next two decisions are logged."""
        mine = -1 if snap is None else snap["n"]
        for q in sorted(replay.glob("stream_*.pt"), key=lambda q: -int(q.stem.split("_")[1])):
            n_s = int(q.stem.split("_")[1])
            if n_s <= mine:
                return None
            if n_s + 1 not in by_n or n_s + 2 not in by_n:
                continue
            try:
                s_ = torch.load(q, map_location=a.device, weights_only=True)
            except (OSError, RuntimeError, EOFError):
                continue  # dropped from the ring meanwhile
            img = frame_of(n_s)
            s_["grid"] = grid_of_frame(img)
            s_["slot_src"] = slot_source(img, s_["grid"])
            return s_
        return None

    def drive_of(ids_list, turn) -> tuple[float | None, float | None]:
        if not ("energy" in drives_set and energy.trace):
            return None, None
        runs_ = image_runs(ids_list, image_token, [turn["state"]])
        d_ = energy_drive(energy.trace, runs_, site_w)
        g_ = energy_drive(energy.trace_signed, runs_, site_w) if energy.trace_signed else None
        energy.trace, energy.trace_signed = {}, {}
        return (d_[0] if d_ else None), (g_[0] if g_ else None)

    def forward_turn(s_, row, seed: int, hold: bool) -> dict:
        """One turn's forward with the graph from snapshot s_, and what the step needs from it. hold: its saved
        tensors skip autograd's version check, so it survives in-place weight changes until the next step's
        backward."""
        text = base_text.replace(USER_TEXT, query.text(s_["grid"]) + USER_TEXT, 1)  # the previous frame's slots
        query.prev = s_["slot_src"]
        inps, turns_, tids_ = stream_window(model, proc, s_, [row], [frame_of(row["n"])], text, think_ids_,
                                            exact_tail=True)
        inp_, turn_ = inps, turns_[0]
        ids_list_ = inp_["input_ids"][0].tolist()
        keep_act_ = [p - 1 for p in turn_["action"]]
        energy.begin_step(seed=seed, at_rest=False)
        with held_graph() if hold else contextlib.nullcontext():
            out_ = model(**inp_, output_hidden_states=True, logits_to_keep=torch.tensor(keep_act_, device=a.device))
        nxt_ = continue_snapshot(inp_["past_key_values"], s_, len(ids_list_), int(inp_["position_ids"].max()) + 1,
                                 owed_after(row, tok), row["n"])
        nxt_["grid"] = inp_["image_grid_thw"][0].tolist()
        nxt_["slot_src"] = query.prev
        drive_, gap_ = drive_of(ids_list_, turn_)
        f = {"n": row["n"], "inp": inp_, "turn": turn_, "tids": tids_, "ids_list": ids_list_,
             "keep_act": keep_act_, "hs": out_.hidden_states, "logits": out_.logits[0], "nxt": nxt_,
             "drive": drive_, "gap": gap_, "energy_aux": energy.aux_loss(), "energy_kl": energy.kl_loss(),
             "merges": lora.merges}
        energy.end_step()
        return f

    K = a.credit_lag
    frust_ema = None  # the critic advantage's 10-step average
    surp = {"v": None, "n": 0}  # noop_dev: per (cell, dim) residual variance of the slots
    idle_raw = ">0 0 0 ;   ;   ;   ;   ;   ;  " + ACTION_END  # the idle action as the actor samples it
    # sampled stops at " <|" (the end tag's first token); the rest of the tag is owed to the next turn
    idle_ids = tok.encode(idle_raw[:-len("action_end|>")], add_special_tokens=False)

    def slot_column(hs_, ids_, turn_, grid_):
        """The column at the slots opening a turn (its prediction of the turn's frame) and the frame's target
        cells, as PerTokenTether.step_slots takes them for chunk 0; (None, None) without slots."""
        img_ = image_runs(ids_, image_token, [turn_["state"]])[0]
        sl_ = [r_ for r_ in query.slot_runs(ids_) if r_[1] <= img_[0]]
        if not sl_:
            return None, None
        P_ = torch.stack([hs_[j + 1][0, sl_[-1][0]:sl_[-1][1]] for j in range(a.tether_chunk)]).mean(0).float()
        T_ = pool_cells(hs_[0][0, img_[0]:img_[1]], *merged_grid(grid_), query.k).float()
        return P_, T_

    class _Stop(Exception):
        pass

    @torch.no_grad()
    def idle_column(rows_, s_) -> torch.Tensor | None:
        """noop_dev: the slots' prediction of rows_[-1]'s frame had rows_[0]'s action been idle. Forwards rows_
        from snapshot s_ with that action replaced, through the tethered layers only (a hook stops the forward),
        with energy and the step meter off and the slot source restored."""
        rows_cf = [{**rows_[0], "sampled": idle_ids, "raw": idle_raw, "thought": None}] + list(rows_[1:])
        texts, grid_p, frames = [], s_["grid"], []
        for r_ in rows_cf:
            texts.append(base_text.replace(USER_TEXT, query.text(grid_p) + USER_TEXT, 1))
            frames.append(frame_of(r_["n"]))
            grid_p = grid_of_frame(frames[-1])
        inp_, turns_, _ = stream_window(model, proc, s_, rows_cf, frames, texts, think_ids_, exact_tail=True)
        layers_, caught = model.model.language_model.layers, {}

        def keep(j):
            def h(_m, _i, out):
                caught[j] = out[0] if isinstance(out, tuple) else out
                if j == a.tether_chunk - 1:
                    raise _Stop
            return h

        hds = [layers_[j].register_forward_hook(keep(j)) for j in range(a.tether_chunk)]
        was = (energy.enabled, meter.active, query.prev)
        energy.enabled, meter.active, query.prev = False, False, s_["slot_src"]
        try:
            model(**inp_, logits_to_keep=1)
        except _Stop:
            pass
        finally:
            for h_ in hds:
                h_.remove()
            energy.enabled, meter.active, query.prev = was
        ids_ = inp_["input_ids"][0].tolist()
        img_ = image_runs(ids_, image_token, [turns_[-1]["state"]])[0]
        sl_ = [r_ for r_ in query.slot_runs(ids_) if r_[1] <= img_[0]]
        if not sl_ or len(caught) < a.tether_chunk:
            return None
        return torch.stack([caught[j][0, sl_[-1][0]:sl_[-1][1]] for j in range(a.tether_chunk)]).mean(0).float()

    held_q: list = []  # turns t+1 .. t+K+1 forwarded by the last step (graphs held); refwd: turns forwarded twice
    refwd = 0
    while (not a.seconds or time.time() - t_start < a.seconds) and (not a.steps or step < a.steps):
        if a.probe_every and time.time() - last_probe > a.probe_every:
            last_probe = time.time()
            probe()
        t0 = time.time()
        rows = read_rows(run / "actor.jsonl", replay)
        by_n = {r["n"]: r for r in rows}
        fresh = jump(by_n)
        if fresh is not None:
            snap, jumps, held_q = fresh, jumps + 1, []
            tether.reset()
        if snap is None or any(snap["n"] + 2 + j not in by_n for j in range(K + 1)):
            if snap is None and len(rows) > 300 and not any(replay.glob("stream_*.pt")):
                raise SystemExit("300 decisions and no actor stream snapshot; run the actor with "
                                 "--stream-snapshot-every")
            time.sleep(0.05)
            continue
        want = [by_n[snap["n"] + 1 + j] for j in range(K + 2)]  # turns t .. t+K+1
        row_t = want[0]
        assert not row_t.get("intero_text") and not row_t.get("thought"), "interoception and thoughts are unsupported"
        if not all(r_.get("sampled") for r_ in want):
            snap, held_q = None, []  # a turn without logged tokens: the stream cannot be followed; wait for a snapshot
            continue
        if base_text is None:
            base_text = turn_text(proc, system, USER_TEXT, PREFILL_DIRECT)
        energy.enabled = a.dose > 0
        energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
        # turn t: the forward held from the last step, unless a merge or jump came between
        valid = lambda f_, r_: f_["n"] == r_["n"] and f_["merges"] == lora.merges  # noqa: E731
        cur = held_q[0] if held_q and valid(held_q[0], row_t) else None
        if cur is None:
            held_q = []  # free stale graphs before the new forwards
            cur = forward_turn(snap, row_t, a.seed * 1_000_003 + step, hold=False)
            refwd += 1
        # turns t+1 .. t+K+1, graphs held for the steps that train them; detached, t+1 gives turn t's tether
        # target and t+K -> t+K+1 its reward
        meter.begin_step()  # the step meter samples the newly forwarded turn's tokens
        fut, prev_f = [], cur
        for j in range(1, K + 2):
            f_ = held_q[j] if j < len(held_q) and valid(held_q[j], want[j]) else None
            if f_ is None:
                f_ = forward_turn(prev_f["nxt"], want[j], a.seed * 1_000_003 + step + j, hold=True)
            fut.append(f_)
            prev_f = f_
        held_q = []
        rw_a, rw_b = (cur if K == 0 else fut[K - 1]), fut[K]  # the transition credited to turn t's action
        inp, turn, tids, ids_list, keep_act = (cur[k] for k in ("inp", "turn", "tids", "ids_list", "keep_act"))
        hs, logits, nxt, gap_t = cur["hs"], cur["logits"], cur["nxt"], cur["gap"]
        drive_t, drive_n = rw_a["drive"], rw_b["drive"]
        energy_aux, energy_kl = cur["energy_aux"], cur["energy_kl"]
        grid_t = inp["image_grid_thw"][0].tolist()
        hs_a = tuple(h.detach() for h in rw_a["hs"])
        hs_b = tuple(h.detach() for h in rw_b["hs"])
        grid_b = rw_b["inp"]["image_grid_thw"][0].tolist()
        turn_a, turn_b = rw_a["turn"], rw_b["turn"]
        ids_a, ids_b = rw_a["ids_list"], rw_b["ids_list"]
        n_a, n_b = rw_a["n"], rw_b["n"]
        cur = rw_a = rw_b = None
        # rewards for turn t
        per_drive: dict[str, dict[int, float]] = {}
        if "energy" in drives_set and drive_t is not None and drive_n is not None:
            per_drive["energy"] = {0: drive_t - drive_n}  # energy is carried, never reset: no position baseline
        if episodic is not None:
            run_a = image_runs(ids_a, image_token, [turn_a["state"]])[0]
            run_b = image_runs(ids_b, image_token, [turn_b["state"]])[0]
            reps = torch.stack([hs_a[a.novelty_layer][0, run_a[0]:run_a[1]].mean(0),
                                hs_b[a.novelty_layer][0, run_b[0]:run_b[1]].mean(0)]).float()
            per_drive["episodic"] = {0: episodic(reps, [n_a, n_b])[1]}
        surp_s = None
        if "noop_dev" in drives_set:  # the slots' error on the credited frame t+K+1
            with torch.no_grad():
                P_b, T_b = slot_column(hs_b, ids_b, turn_b, grid_b)
            if P_b is not None:
                res_ = (T_b - P_b).pow(2)
                if surp["v"] is None or surp["v"].shape != res_.shape:
                    surp["v"], surp["n"] = res_.clone(), 0
                v_ = surp["v"].clamp(min=1e-6)  # the variance before this turn
                # no reward until v has seen 20 turns: the first ratios run to 1e6 and would set RewardMix's
                # (never forgotten) scale for the whole run
                if surp["n"] >= 20:
                    t_i = time.time()
                    P_0 = idle_column(want[:K + 2], snap)
                    surp_s = round(time.time() - t_i, 3)
                    if P_0 is not None and P_0.shape == T_b.shape:
                        per_drive["noop_dev"] = {0: float(0.5 * ((T_b - P_0).pow(2) / v_).sum())}
                surp["n"] += 1
                alpha_s = max(1.0 / surp["n"], 0.01)
                surp["v"] = (1 - alpha_s) * surp["v"] + alpha_s * res_
        sp_err = None
        if selfpred is not None:  # learning progress of the self-predictor, on the credited transition
            sp_err = selfpred.step(hs_a, turn_a["state"], hs_b, turn_b["state"])
            progress_meter.update(sp_err)
            per_drive["progress"] = {0: progress_meter.progress(progress_meter.windows[0])}
        rewards = mix(per_drive) if per_drive and all(per_drive.values()) else {}
        # the prediction of turn t's next frame: the slots opening turn t predict turn t's frame
        img_run = image_runs(ids_list, image_token, [turn["state"]])[0]
        img_idx = torch.arange(*img_run, device=a.device)
        slot_run = [r_ for r_ in query.slot_runs(ids_list) if r_[1] <= img_run[0]]
        slot_idx = torch.arange(*slot_run[-1], device=a.device) if slot_run else img_idx[:0]
        tres = tether.step_slots(hs, slot_idx, img_idx, grid_t, pool=query.k)
        # the critic: one transition
        loss_critic, adv, critic_info = None, {}, {}
        if rewards:
            c_t = hs_a[-1][0, turn_a["state"]].float()
            c_n = hs_b[-1][0, turn_b["state"]].float()
            loss_critic, adv0, critic_info = critic.step_one(c_t, {"energy": rewards[0]}, c_n)
            adv = {0: adv0} if adv0 is not None else {}
        # PPO on turn t's sampled tokens
        act_logits = logits[:len(keep_act), vocab].float()
        pos = torch.tensor(turn["action"], device=a.device)
        tgt = vocab_index[tids[pos]]
        ok = tgt >= 0
        allowed = turn_mask(grammar, tgt.tolist()).to(a.device)
        lp_all, plp = masked_log_probs(act_logits, allowed)
        lp_all = lp_all.clamp(min=-30.0)  # a target outside the mask (never sampled so) stays finite
        lp_tok = torch.where(ok, lp_all.gather(1, tgt.clamp(min=0)[:, None])[:, 0],
                             torch.zeros_like(tgt, dtype=torch.float))
        ent = -plp.sum(-1)[ok].mean()
        loss_pg = torch.zeros((), device=a.device)
        matched = 0
        if 0 in adv and tids[pos].tolist() == row_t.get("sampled"):
            matched = 1
            ratio = torch.exp(lp_tok - torch.tensor(row_t["sampled_logp"], device=a.device))
            loss_pg = -torch.min(ratio * adv[0], ratio.clamp(1 - a.ppo_eps, 1 + a.ppo_eps) * adv[0]).mean()
        # health
        pr = participation_ratio(hs[CENTRE][0])
        lam = dual.lam
        loss_h = (lam * torch.relu(dual.floor - pr) / dual.floor) if dual.floor else torch.zeros((), device=a.device)
        loss = a.w_pg * loss_pg + a.w_health * loss_h
        if loss_critic is not None:
            loss = loss + loss_critic
        if energy_aux is not None or energy_kl is not None:
            loss = loss + 0.0 * hs[-1].float().mean()  # the backward reaches every energy site
        grad_norm, grad_norm_t = apply_update(loss, a.w_tether * tres["tether_loss"] if tres is not None else None)
        shares = energy.setpoint_shares() if energy_aux is not None else {}
        dzs = meter.after_update()
        drive_out = None
        if 0 in adv:
            # frustration (extinction bursts): the critic predicts (explained variance > 0.5: frustration needs
            # a learned expectation, Amsel & Ward 1965) and the 10-step average of its advantage is below -0.69,
            # 3 noise standard deviations of that average on unit-variance advantages (sqrt(0.1 / 1.9) = 0.23)
            frust_ema = float(adv[0]) if frust_ema is None else 0.9 * frust_ema + 0.1 * float(adv[0])
            beta_ = float(critic_info.get("energy", {}).get("beta", 0.0))
            drive_out = {"frustrated": bool(beta_ > 0.5 and frust_ema < -0.69), "ema": round(frust_ema, 4),
                         "beta": round(beta_, 4), "t": round(time.time(), 2)}
            write_atomic(run / "drive.json", json.dumps(drive_out))
        del hs, hs_a, hs_b, logits, loss
        held_q, fut = fut, None  # one reference: a jump or merge then frees them before re-forwarding
        step += 1
        dual.update(float(pr))
        synced, ret = finish_step()
        snap = nxt
        row = {"t": round(time.time(), 3), "step": step, "turn": row_t["n"],
               "newest_decision": rows[-1]["n"], "behind": rows[-1]["n"] - want[-1]["n"], "jumps": jumps,
               "credit_lag": K, "reward_turns": [n_a, n_b],
               **({"selfpred_err": round(sp_err, 5)} if sp_err is not None else {}),
               **({"idle_fwd_s": surp_s} if surp_s is not None else {}),
               **({"drive_signal": drive_out} if drive_out is not None else {}),
               "reforwarded": refwd,
               "reward_mean": round(rewards[0], 4) if rewards else None,
               **({f"reward_{k}": round(v[0], 4) for k, v in per_drive.items() if v}),
               "logp_mean": round(float(lp_tok[ok].mean()), 3), "loss_pg": round(float(loss_pg), 4),
               "ppo_turns": matched, "pr": round(float(pr), 3),
               "floor": dual.floor, "lam": round(lam, 4), "ent": round(float(ent), 4), "dose": round(a.dose, 4),
               "energy_changed": energy.changed_count() if a.dose > 0 else 0,
               "energy_intervened": energy.intervened_count() if a.dose > 0 else 0,
               **({"energy_aux": round(float(energy_aux), 3)} if energy_aux is not None else {}),
               **({"energy_kl": round(float(energy_kl), 4)} if energy_kl is not None else {}),
               **({"energy_gap": round(gap_t, 4)} if gap_t is not None else {}),
               **({"sp_share_max": round(max(shares.values()), 3)} if shares else {}),
               **({"dz_max": round(max(dzs.values()), 4)} if dzs else {}),
               **({"critic_loss": round(float(loss_critic), 4)} if loss_critic is not None else {}),
               **{f"critic_{h}_{k}": v for h, d_ in critic_info.items() for k, v in d_.items()},
               "grad_norm": round(grad_norm, 3),
               **({"grad_norm_tether": round(grad_norm_t, 3)} if grad_norm_t is not None else {}),
               "tokens": len(ids_list), "seconds": round(time.time() - t0, 3), "synced": synced,
               "gpu_gib": round(torch.cuda.max_memory_allocated(a.device) / 2**30, 2), **ret}
        if drive_t is not None:
            row["drive"] = [round(drive_t, 4), round(drive_n, 4) if drive_n is not None else None]
        if tres is not None:
            row.update({k: tres[k] for k in ("tether_mse", "tether_copy_mse", "tether_chunk_mse",
                                             "tether_chunk_copy_mse", "tether_top_mse", "tether_top_copy_mse",
                                             "tether_raw_copy_mse", "pair_skill") if k in tres})
            row["query_pool"] = query.k
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if step <= 3 or step % 50 == 0:
            print(json.dumps(row), flush=True)
    # the learner's effective weights at the end (merged + current adapter), for the actor-drift check
    # (tools/probes/lora_drift.py against the actor's lora_actor_final.pt); fp32 math here, cast on the CPU
    with torch.no_grad():
        eff = {name + ".weight": (lin.weight.float() + lora.scale * lora.B[name.replace(".", "_")].float()
                                  @ lora.A[name.replace(".", "_")].float()).cpu().half()
               for name, lin in linears.items()}
    torch.save({"seq": publisher.seq, "weights": eff}, run / "lora_learner_final.pt")


if __name__ == "__main__":
    main()
