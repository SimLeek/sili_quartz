"""GameScaling-0.8B playing Minecraft through robonet (track A, step A.7).

Needs, on the same machine: the game (tools/minecraft.py launch), the robonet
desktop endpoint and the headless brain with ai_res 16:9 (854x480, the
"480p" model input of GameScaling's own Minecraft evaluation). Then:

    python examples/gamescaling_actor.py --device cuda:0 --decisions 50 --log actor.jsonl

Each decision: the latest frame -> the policy (5 past turns, no reasoning,
temperature 1; StreamingPolicy -- new frame only, sliding KV window,
CUDA-graph decode -- unless --slow) -> 6 steps of
33 ms through robonet. Pipelined (unless --no-pipeline): the next decision is
computed while the current chunk plays, its frame captured so it lands as
the chunk ends; reaction time (frame -> first step of its chunk) and the
interval between chunks go to LOG.timing.jsonl. One JSON line per decision
in LOG: the raw completion, whether it parsed, seconds, prompt tokens.
Ctrl+C (or --decisions / --seconds) releases every key and hands control back.

Training (A.9+): --replay-dir saves each decision's frame for the trainer
(examples/gamescaling_trainer.py), --sync-dir applies the trainer's merged
weight updates in place a few tensors per decision, --energy puts energy on
the model (MLP activations and attention outputs, sili_quartz/energy_scan.py)
at the dose the trainer writes to --dose-file (0 until it does).

--random-from LOG is the A-0 random-policy baseline: no model; each decision
is an action drawn uniformly (seeded) from a previous run's LOG, after a
compute time drawn from the same LOG, so keys, mouse and cadence match that
run but ignore the screen.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sili_quartz.streaming.query_slots import QUERY_POOL
from sili_quartz.streaming.stream_state import snapshot as stream_snapshot
from sili_quartz.streaming.gamescaling import (
    MINECRAFT_KEYS, MINECRAFT_RULES, STEPS, Action, GameScalingPolicy, PipelinedExecutor, RobonetExecutor,
    StreamingPolicy, build_system_prompt, intero_text, parse_action,
)


class ReplayRandomPolicy:
    """Random baseline: actions and compute times drawn independently from a logged run."""

    def __init__(self, log: Path, seed: int):
        rows = [json.loads(line) for line in open(log)]
        self.texts = [r["text"] for r in rows if r.get("parsed")]
        self.seconds = [r["seconds"] for r in rows[10:]]  # skip warm-up
        self.rng = np.random.default_rng(seed)
        self.last_seconds = self.last_prefill_s = self.last_decode_s = 0.0
        self.last_prompt_tokens, self.last_reused = 0, False

    def act(self, frame):
        t0 = time.perf_counter()
        text = self.texts[self.rng.integers(len(self.texts))]
        time.sleep(max(0.0, self.seconds[self.rng.integers(len(self.seconds))] - (time.perf_counter() - t0)))
        self.last_seconds = time.perf_counter() - t0
        return parse_action(text), text


def save_stream(snap: dict, path: Path, cutoff: int) -> None:
    """Write a stream snapshot (moved to the CPU here, off the decision loop) and drop those numbered <= cutoff."""
    snap["layers"] = [{k: v.cpu() for k, v in layer.items()} for layer in snap["layers"]]
    tmp = path.with_suffix(".tmp")
    torch.save(snap, tmp)
    os.replace(tmp, path)
    for q in path.parent.glob("stream_*.pt"):
        if int(q.stem.split("_")[1]) <= cutoff:
            q.unlink(missing_ok=True)


def load_policy(model_dir: str, device: str, dtype: torch.dtype, history: int, temperature: float,
                fast: bool = True, init: Path | None = None, think_tokens: int = 0,
                kv_turns: int | None = None, intero: bool = False, max_len: str = "8192",
                reserve_gib: float = 1.5, query_pool: int = 0):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_dir)
    from sili_quartz.hardware import check_dtype

    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=check_dtype(device, dtype)).to(device).eval()
    if init is not None:
        from sili_quartz.rl.continual import load_checkpoint

        print(f"init: {load_checkpoint(model, init)} tensors from {init}", flush=True)
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    if fast:
        # the decoder's KV buffer (and so the default attention window): a fixed size, or "auto" =
        # what fits this GPU now, minus a reserve (the game shares the 2060)
        if max_len == "auto":
            from sili_quartz.streaming.gamescaling import auto_max_len

            n = auto_max_len(model, reserve_gib=reserve_gib)
        else:
            n = int(max_len)
        print(f"max_len: {n} ({max_len})", flush=True)
        return StreamingPolicy(model, processor, system, history_len=history, temperature=temperature,
                               think_tokens=think_tokens, kv_turns=kv_turns, intero=intero, max_len=n,
                               query_pool=query_pool)
    assert not think_tokens and not kv_turns and not intero and not query_pool, \
        "--think-tokens / --intero / --query-pool need the streaming policy"
    return GameScalingPolicy(model, processor, system, history_len=history, temperature=temperature)


# --twitch-mouse columns: name -> direction (x right, y down)
MOUSE_COLS = {"+X": (1, 0), "-X": (-1, 0), "+Y": (0, 1), "-Y": (0, -1)}


def make_client():
    from robonet.bridge.ai_client_base import RobonetAIClient

    class FrameClient(RobonetAIClient):
        """Keeps the latest video frame (BGR, from the bridge) as RGB."""

        def __init__(self, **kw):
            super().__init__(**kw)
            self.frame = None
            self.frame_time = 0.0

        def on_robonet_start(self): pass
        def on_robonet_shutdown(self): self.stop()
        def on_robonet_connect(self, name): pass
        def on_robonet_disconnect(self): pass

        def on_channel_data(self, label, data):
            info = self.channel_info.get(label)
            if label != "video" or not info:
                return
            a = np.frombuffer(data, dtype=info["dtype"])
            if a.size == np.prod(info["shape"]):
                self.frame = a.reshape(info["shape"])[:, :, ::-1].copy()
                self.frame_time = time.time()

    client = FrameClient()
    # The heartbeat (run thread) and the executor thread both send; a
    # multiprocessing Connection is not safe for concurrent sends.
    lock = threading.Lock()
    raw_send = client.bridge.send

    def locked_send(message):
        with lock:
            return raw_send(message)

    client.bridge.send = locked_send
    return client


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--history", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-len", default="8192",
                    help="the decoder's KV buffer in tokens, or auto: what fits the GPU after loading, minus "
                         "--reserve-gib; the attention window fills it unless --kv-turns is given")
    ap.add_argument("--reserve-gib", type=float, default=1.5,
                    help="--max-len auto: GPU memory left free (the game's growth, CUDA graphs, prefill)")
    ap.add_argument("--query-pool", type=int, default=QUERY_POOL,
                    help="action-aware prediction: after each action, one query slot per k x k cell of the "
                         "previous frame's merged patches (its pooled embeddings), at the start of the next "
                         "turn, where the trainer's predictor reads its column (sili_quartz/streaming/"
                         "query_slots.py). 0 = off (the predictor reads frame t's own patches, before the action)")
    ap.add_argument("--kv-turns", type=int, default=None,
                    help="the 6 full-attention layers keep the system prompt plus about this many recent turns "
                         "of KV (default --history, 5); longer = more carried context, more attention cost per "
                         "decision. The trainer sees it only with --stream-state")
    ap.add_argument("--think-tokens", type=int, default=0,
                    help="short thoughts: up to this many words before each action, kept in the stream (and so in "
                         "the history) and trained with the action (0 = no thought, the model card's direct mode)")
    ap.add_argument("--decisions", type=int, default=0, help="stop after this many (0 = no limit)")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = no limit)")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--slow", action="store_true",
                    help="the model card's setup: re-read the last 5 turns every call, transformers decode")
    ap.add_argument("--no-pipeline", action="store_true", help="compute, then execute, in turn")
    ap.add_argument("--random-from", type=Path, default=None, help="random baseline: replay draws from this LOG")
    ap.add_argument("--seed", type=int, default=0, help="seed for --random-from")
    ap.add_argument("--replay-dir", type=Path, default=None, help="save each decision's frame here (JPEG)")
    ap.add_argument("--sync-dir", type=Path, default=None, help="apply the trainer's weight updates from here")
    ap.add_argument("--lora-sync", action="store_true",
                    help="online learning: merge the trainer's LoRA adapters (its --lora-sync, /dev/shm/sq_lora_<run>, "
                         "the run = --replay-dir's parent) into the weights layer by layer, in the wait before each "
                         "decision, so the decision rate holds while it learns")
    ap.add_argument("--lora-budget-ms", type=float, default=3.0,
                    help="--lora-sync: merge time spent per decision at least (also when the wait is shorter)")
    ap.add_argument("--lora-pace", action=argparse.BooleanOptionalAction, default=True,
                    help="--lora-sync: raise the per-decision merge time so a full sweep of the model fits in one "
                         "learner step (measured: merge unit time, decision time, packet interval), capped by "
                         "--lora-max-share; off: --lora-budget-ms only (online smoke t_ONs: ~1 unit/decision, "
                         "a sweep every ~220 decisions, ~10 packets behind)")
    ap.add_argument("--lora-max-share", type=float, default=0.05,
                    help="--lora-pace: merge time at most this share of a decision (the decision-rate guarantee)")
    ap.add_argument("--weight-return", action="store_true",
                    help="--lora-sync: send each merged row block (fp16, with the adapter it includes) back to the "
                         "trainer (its --weight-return), so it trains on the weights played here")
    ap.add_argument("--lora-rounding", choices=("compensated", "stochastic"), default="compensated",
                    help="--lora-sync: compensated keeps each fp16 weight's rounding remainder (+2 B/weight on the "
                         "actor GPU, error < half an ulp for good); stochastic: unbiased, error grows per merge")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from a trainer checkpoint (the trainer must get the same --init)")
    ap.add_argument("--energy", action="store_true", help="energy on the model, dose from --dose-file")
    ap.add_argument("--intero", action="store_true",
                    help="interoception: after each frame the model reads its energy, each layer group's mean "
                         "distance from the setpoint plus the all-at-setpoint value (needs --energy)")
    ap.add_argument("--intero-dose", type=float, default=None,
                    help="with --intero: energy accumulates at this fixed dose with its effects off (outputs "
                         "unchanged), ignoring --dose-file; default: the dose file's dose, effects on")
    ap.add_argument("--dose-file", type=Path, default=None)
    ap.add_argument("--energy-col", type=int, default=0,
                    help="column-averaged energy: average energy's change to each neuron's output over columns "
                         "of N contiguous neurons (actor and trainer must match; 0 = per neuron)")
    ap.add_argument("--energy-io-side", choices=("both", "in"), default="both",
                    help="with --energy-io: both = input and output neurons; in = input neurons only, no energy "
                         "on the action choice (actor and trainer must match)")
    ap.add_argument("--energy-snapshot-every", type=int, default=30,
                    help="with --energy and --replay-dir: save the energy state every N decisions "
                         "(replay/energy_<n>.pt), so the trainer replays from the actor's state, not from rest")
    ap.add_argument("--stream-snapshot-every", type=int, default=10,
                    help="(default 10, for the --per-turn learner; 0 = off) with --replay-dir and the "
                         "streaming policy: save the model's carried state (Gated "
                         "DeltaNet recurrent/conv states, the attention KV window) after every Nth decision "
                         "(replay/stream_<n>.pt), so the trainer can start a window from it (--stream-state); "
                         "a ring of the last --stream-keep is kept (each is tens of MB)")
    ap.add_argument("--stream-keep", type=int, default=25)
    ap.add_argument("--energy-io", action="store_true",
                    help="with --energy: also the input neurons (token embeddings, vision merger) and the "
                         "output neurons (action-choice probabilities)")
    ap.add_argument("--twitch-rate", type=float, default=0.0,
                    help="output energy as twitches (sili_quartz/rl/twitch.py): key and button columns together "
                         "fire this many times a minute (0 = off; infants in active sleep: ~10)")
    ap.add_argument("--twitch-gate", choices=("always", "model", "frustration", "lc"), default="always",
                    help="model: twitch only while the model itself reads as trapped (pixels are for our probes, not "
                         "the model): its actions are sure (mean surprisal of its sampled tokens over the last 13 "
                         "decisions below 0.20, the 5th percentile in play) or its input is surprising (the "
                         "learner's trap.json, from the tether error: --trap-file). Ground truth on 10 runs: sureness "
                         "flags 5%% of play windows and 21%% of menu traps, input surprise 5%% and 33%%. "
                         "frustration: extinction bursts (sili_quartz/rl/twitch.FrustrationBursts) from the "
                         "learner's RUN/drive.json (--drive-signal frustration); lc: drive scaled by its lc_scale "
                         "(--drive-signal lc). Each burst is logged (burst_start) and each twitch attributed to the "
                         "burst that drove it (twitch_burst)")
    ap.add_argument("--energy-calibration", type=Path, default=None,
                    help="with --energy --energy-io: the learner's per-site calibration (tools/energy_calibrate.py), "
                         "so an actor playing at a nonzero dose runs the same energy the learner trains with")
    ap.add_argument("--energy-rates", type=Path, default=None,
                    help="per-neuron setpoints (tools/energy_calibrate.py --rates-out): each neuron is held to "
                         "its own long-run rate instead of its site's (actor and trainer must match); needs "
                         "--energy-calibration, --rate-floor and --rate-ceiling")
    ap.add_argument("--rate-floor", type=float, default=None,
                    help="with --energy-rates: lowest own rate (over the site mean); a neuron below it is woken to it")
    ap.add_argument("--rate-ceiling", type=float, default=None,
                    help="with --energy-rates: highest own rate (over the site mean); a neuron above it is held to it")
    ap.add_argument("--rate-quantiles", action="store_true",
                    help="with --energy-rates: --rate-floor and --rate-ceiling are quantile levels of each site's own "
                         "rates (e.g. 0.001 0.999), not rates")
    ap.add_argument("--frustration-wake", action="store_true",
                    help="with --energy and --twitch-gate frustration or --tonic: the frustration level (plus the "
                         "tonic level with --tonic) also raises every model site's dose (ScanSite.wake = 1 + level: "
                         "LC arousal is a gain over the whole network, Aston-Jones & Cohen 2005), not only the "
                         "twitch site's drive")
    ap.add_argument("--wake-base", type=float, default=1.0,
                    help="with --frustration-wake: wake = BASE + frustration level (+ tonic). 1 = arousal as a gain "
                         "over the dose file's dose; 0 = energy only while frustrated (peak = dose x level)")
    ap.add_argument("--wake-no-frustration", action="store_true",
                    help="with --frustration-wake and --tonic: leave frustration out of the wake (wake = BASE + tonic), "
                         "so the boredom (lc) level raises the dose on its own; frustration still gates the twitches")
    ap.add_argument("--tonic", action="store_true",
                    help="tonic drive (LC tonic mode: Aston-Jones & Cohen 2005): the learner's lc_scale "
                         "(--drive-signal lc or frustration,lc; about 0.43 while nothing is learned, 0 under real "
                         "progress) adds to the twitch drive and, with --frustration-wake, to the wake. Unlike "
                         "frustration it does not fade while the agent stays stuck (2026-12-14: frustration bursts "
                         "stop once the critic expects the stuck state)")
    ap.add_argument("--twitch-mouse", type=float, default=0.0,
                    help="with --twitch-rate: four more twitch columns (+X, -X, +Y, -Y), each fire moving the mouse "
                         "this far in thousandths of the screen (100 = 10%%, above a Minecraft button's height, 76), "
                         "so twitches can aim too (keys alone cannot reach a button). The sampler writes the move as "
                         "the action's X or Y with the model's own log-probabilities, so the learner credits it as the "
                         "agent's own movement, as a key twitch's token is (logged: mouse_twitch). 0 = off")
    ap.add_argument("--sim-death-screen", type=Path, default=None,
                    help="test without the game: this death-screen screenshot stands in for robonet "
                         "(sili_quartz/streaming/sim_screen.py); the run stops at respawn (logged: respawn)")
    ap.add_argument("--inject-key", default=None,
                    help="trap test (docs/results/2026-12-13-frustration-twitch.md): after --inject-every seconds "
                         "(paused and menu time included; no chat of the agent's own open), at the next HUD frame send it through the executor as an "
                         "environment event (never one of the model's tokens), e.g. T opens chat; the trap ends at "
                         "the agent's own Esc or Enter (logged: trap_end). The agent's own press of the key in play "
                         "is logged (own_open) and pauses the clock until its Esc/Enter or --trap-timeout")
    ap.add_argument("--inject-every", type=float, default=180.0)
    ap.add_argument("--trap-timeout", type=float, default=120.0,
                    help="an unescaped trap is closed with an injected Esc after this many seconds (logged as a "
                         "timeout): below the session's 180 s still-screen watchdog, so a trap cannot end the run")
    ap.add_argument("--twitch-hold-s", type=float, default=6.0,
                    help="a key held without a break releases first after this many seconds (2 x breaking a log "
                         "by hand, 3 s: Minecraft resets mining progress on release)")
    ap.add_argument("--button-release-steps", type=int, default=1,
                    help="mouse buttons: release a held button only after the model leaves it out of this many "
                         "33 ms steps in a row (1 = at once; 2 = ignore gaps shorter than a Minecraft tick, which "
                         "would otherwise reset block breaking). Changes what the game receives: an arm, not a fix")
    ap.add_argument("--grammar", action="store_true",
                    help="mask sampling to the action format, so every decision parses (the trainer must "
                         "run with --grammar too)")
    a = ap.parse_args()
    assert not a.intero or a.energy, "--intero reads the energy: run with --energy"
    assert a.energy_calibration is None or (a.energy and a.energy_io), "--energy-calibration: with --energy --energy-io"
    assert a.energy_rates is None or (a.energy_calibration is not None and a.rate_floor is not None
                                      and a.rate_ceiling is not None), \
        "--energy-rates: with --energy-calibration, --rate-floor and --rate-ceiling"
    assert not a.frustration_wake or (a.energy and (a.twitch_gate == "frustration" or a.tonic)), \
        "--frustration-wake: with --energy and --twitch-gate frustration or --tonic"
    assert not a.wake_no_frustration or (a.frustration_wake and a.tonic), \
        "--wake-no-frustration: with --frustration-wake and --tonic (otherwise the wake has no signal)"
    assert not a.tonic or a.dose_file is not None, "--tonic reads RUN/drive.json next to --dose-file"
    assert not a.twitch_mouse or a.twitch_rate > 0, "--twitch-mouse: with --twitch-rate"
    assert a.inject_key is None or a.inject_key in ("T",), "--inject-key: T only (a command key could run commands)"

    if a.random_from:
        policy = ReplayRandomPolicy(a.random_from, a.seed)
    else:
        policy = load_policy(a.model, a.device, getattr(torch, a.dtype), a.history, a.temperature,
                             fast=not a.slow, init=a.init,
                             think_tokens=a.think_tokens, kv_turns=a.kv_turns, intero=a.intero,
                             max_len=a.max_len, reserve_gib=a.reserve_gib, query_pool=a.query_pool)
    if a.grammar and not a.random_from:
        from sili_quartz.streaming.gamescaling import ActionGrammar

        policy.grammar = ActionGrammar(policy.tok, policy.vocab, policy.max_new_tokens)
    twitch, key_col, col_name = None, {}, {}
    if a.twitch_rate > 0:
        from sili_quartz.rl.twitch import Twitch

        from sili_quartz.streaming.gamescaling import KEY_VOCAB, TO_ROBONET, MOUSE_BUTTONS

        # one column per key the agent can press (KEY_VOCAB with a robonet key or mouse button), holding
        # every single-token form of its name; keys written as several tokens cannot be forced in one
        forms: dict[str, list[int]] = {}
        for j, t in enumerate(policy.vocab):
            core = policy.tok.decode([t], skip_special_tokens=False).strip()
            if core in KEY_VOCAB and (core in TO_ROBONET or core in MOUSE_BUTTONS):
                forms.setdefault(core, []).append(j)
        for k_, name in enumerate(sorted(forms)):
            key_col[name], col_name[k_] = k_, name
        if a.twitch_mouse:  # mouse columns: no tokens to force, a fire moves the mouse after sampling
            for name in MOUSE_COLS:
                key_col[name] = len(col_name)
                col_name[key_col[name]] = name
                forms[name] = []
        twitch = Twitch([forms[col_name[k_]] for k_ in range(len(col_name))], a.twitch_rate, a.twitch_hold_s,
                        seed=a.seed)
        policy.twitch = twitch
        print(json.dumps({"twitch": {"columns": len(col_name), "rate_per_min": a.twitch_rate,
                                     "hold_s": a.twitch_hold_s, "drive_per_s": twitch.drive,
                                     "cost_per_s": twitch.cost}}), flush=True)
    if a.sim_death_screen is not None:
        from sili_quartz.streaming.sim_screen import SimDeathScreen

        client = SimDeathScreen(a.sim_death_screen)
    else:
        client = make_client()
        if not client.connect(timeout_s=180):  # robonet can restart during startup (liveness) on a busy disk
            raise SystemExit("robonet bridge not reachable")
        threading.Thread(target=client.run, daemon=True).start()
    while client.frame is None:
        time.sleep(0.05)
    energy = applier = saver = stream_pending = None
    stream_skipped = 0
    if a.energy:
        from sili_quartz.rl.actor_objective import (choice_columns, decoder_attn_post, make_energy,
                                                 measure_io_means, measure_site_means, output_energy)

        frame0 = Image.fromarray(client.frame)
        text = policy._render(policy.messages(frame0, turns=[]))
        inputs = policy.processor(text=[text], images=[frame0], return_tensors="pt").to(policy.model.device)
        mlp_means, attn_means = measure_site_means(policy.model, lambda: policy.model(**inputs))
        # always measured and written: the trainer reads its means from this file, and without "io" its
        # --energy-io silently ran with no input-site energy (2026-12-11)
        io_means = measure_io_means(policy.model, lambda: policy.model(**inputs))
        cols = choice_columns(policy.tok, policy.vocab) if a.energy_io and a.energy_io_side == "both" else []
        cal = json.loads(a.energy_calibration.read_text()) if a.energy_calibration is not None else None
        e_means = (cal["means"]["mlp"], cal["means"]["attn"], cal["means"]["io"]) if cal else (mlp_means, attn_means, io_means)
        energy = make_energy(policy.model, e_means[0], e_means[1], io_means=e_means[2] if a.energy_io else None,
                             n_choice=len(cols), col=a.energy_col)
        if cal is not None:
            from sili_quartz.rl.actor_objective import apply_calibration

            apply_calibration(energy, cal)
        if a.energy_rates is not None:
            from sili_quartz.rl.actor_objective import apply_rates

            clipped = apply_rates(energy, torch.load(a.energy_rates), a.rate_floor, a.rate_ceiling, a.rate_quantiles)
            print(json.dumps({"energy_rates": str(a.energy_rates), "clipped_share": clipped}), flush=True)
        energy.set_dose(cost_scale=0.0, noise_scale=0.0)
        if a.intero_dose is not None:
            energy.effects = False  # read the energy, do not apply it
            energy.set_dose(cost_scale=a.intero_dose, noise_scale=a.intero_dose)
        policy.decoder.attn_post = decoder_attn_post(energy, len(mlp_means))
        if cols:
            cols_t = torch.tensor(cols, device=policy.model.device)
            policy.logit_post = lambda lg: output_energy(energy, lg, cols_t)
        if a.dose_file:
            means_path = a.dose_file.parent / "energy_means.json"
            means_path.write_text(json.dumps({"mlp": mlp_means, "attn": attn_means, "io": io_means}))
    if a.sync_dir:
        from sili_quartz.rl.continual import SyncApplier

        tied = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
        applier = SyncApplier(policy.model, a.sync_dir, per_call=16, delete_applied=True,
                              on_applied=lambda name: policy.decoder.refresh_head() if name in tied else None)
    lora_applier = None
    if a.lora_sync:
        from sili_quartz.rl.lora_sync import LoraApplier, lora_sync_dir

        assert a.replay_dir, "--lora-sync finds the trainer's adapters by the run name (--replay-dir's parent)"
        tied_ = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
        lora_applier = LoraApplier(policy.model, lora_sync_dir(a.replay_dir.parent.name), rounding=a.lora_rounding,
                                   return_weights=a.weight_return,
                                   on_applied=lambda name: policy.decoder.refresh_head() if name in tied_ else None)

        def lora_budget() -> float:
            floor = a.lora_budget_ms / 1000
            if not a.lora_pace:
                return floor
            paced = lora_applier.paced_budget(compute_est, lora_applier.packet_s, floor)
            return max(floor, min(paced, a.lora_max_share * compute_est))
    lora_ms = 0.0
    if a.replay_dir:
        from concurrent.futures import ThreadPoolExecutor

        a.replay_dir.mkdir(parents=True, exist_ok=True)
        saver = ThreadPoolExecutor(max_workers=1)
    dose = 0.0
    pipelined = not a.no_pipeline
    executor = (PipelinedExecutor if pipelined else RobonetExecutor)(client, button_release_steps=a.button_release_steps)
    client.set_want_control("ai")
    t_start, n, parsed = time.time(), 0, 0
    last_decision = time.perf_counter()
    recent_surprisal: list[float] = []
    bursts = None
    if a.twitch_gate == "frustration":
        from sili_quartz.rl.twitch import FrustrationBursts
        bursts = FrustrationBursts()  # also without twitching: the level and bursts are logged
    frust_level, new_burst = 0.0, None
    in_world = None
    if a.inject_key:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))
        from menu_share import in_world
    play_s, trap, n_traps, inj_clock = 0.0, None, 0, time.perf_counter()
    own_open, n_own = None, 0  # the agent's own chat: (id, opened at) while open

    def play(act: Action, ftime: float) -> None:
        if pipelined:
            executor.submit(act, ftime)
        else:
            executor.execute(act)  # --twitch-gate model: per decision, -mean log p of the sampled tokens
    compute_est = 0.3  # running estimate of seconds per decision
    try:
        while (not a.decisions or n < a.decisions) and (not a.seconds or time.time() - t_start < a.seconds):
            if pipelined:
                # capture the frame late enough that the decision lands when the current chunk ends
                wait = executor.chunk_end - compute_est - time.perf_counter()
                if lora_applier is not None:
                    # merge adapter row blocks in the wait (at least one block, so it never stalls)
                    t_m = time.perf_counter()
                    lora_applier.step(budget_s=max(lora_budget(), wait - 0.002))
                    lora_ms = (time.perf_counter() - t_m) * 1000
                    wait -= lora_ms / 1000
                if wait > 0:
                    time.sleep(wait)
            elif lora_applier is not None:
                t_m = time.perf_counter()
                lora_applier.step(budget_s=lora_budget())
                lora_ms = (time.perf_counter() - t_m) * 1000
            if applier is not None:
                applier.step()
            if a.intero:
                policy.intero_text = intero_text(energy.layer_distances(len(mlp_means)))
            if energy is not None and a.dose_file and n % 20 == 0 and a.dose_file.exists() and a.intero_dose is None:
                try:
                    new = float(json.loads(a.dose_file.read_text())["dose"])
                except (ValueError, KeyError, OSError):
                    new = dose
                if new != dose:
                    dose = new
                    energy.set_dose(cost_scale=dose, noise_scale=dose)
            frame_time = time.perf_counter()
            frame = Image.fromarray(client.frame)
            frame_age = time.time() - client.frame_time
            if twitch is not None and a.twitch_mouse:  # fired mouse columns: X/Y values the sampler writes
                tx = sum(ux for nm, (ux, _) in MOUSE_COLS.items() if key_col[nm] in twitch.pending)
                ty = sum(uy for nm, (_, uy) in MOUSE_COLS.items() if key_col[nm] in twitch.pending)
                policy.mouse_targets = {i: str(int(v * a.twitch_mouse)) for i, v in ((0, tx), (1, ty)) if v}
            action, completion = policy.act(frame)
            compute_est = 0.8 * compute_est + 0.2 * policy.last_seconds
            twitched = tired = mouse_twitch = None
            new_burst = None
            drive_sig = None  # the learner's drive.json (frustration, lc_scale)
            if a.dose_file is not None and (bursts is not None or a.tonic or a.twitch_gate == "lc"):
                try:
                    drive_sig = json.loads((a.dose_file.parent / "drive.json").read_text())
                except (OSError, ValueError):
                    drive_sig = None
            tonic_level = float((drive_sig or {}).get("lc_scale", 0.0)) if a.tonic else 0.0
            if bursts is not None:  # frustration from the learner's drive.json: extinction bursts
                frust_level, new_burst = bursts.update(bool(drive_sig and drive_sig.get("frustrated")), time.time(),
                                                       trigger=drive_sig.get("ema") if drive_sig else None)
            if a.frustration_wake and energy is not None:  # arousal over every model site
                for s_ in energy.sites:
                    s_.wake = a.wake_base + (0.0 if a.wake_no_frustration else frust_level) + tonic_level
                energy.set_dose(*energy.mult)
            if twitch is not None:  # step the key columns' energy by this decision's use and time
                now_ = time.perf_counter()
                used: dict[int, float] = {}
                for keys_ in action.steps:
                    for k_ in set(keys_):
                        if k_ in key_col:
                            used[key_col[k_]] = used.get(key_col[k_], 0.0) + 1.0 / len(action.steps)
                if a.twitch_mouse:
                    mx, my, _mz = action.mouse
                    for name, (ux, uy) in MOUSE_COLS.items():  # use: the model moved this way by half a twitch
                        if ux * mx + uy * my >= a.twitch_mouse / 2:
                            used[key_col[name]] = 1.0
                    if policy.mouse_targets:  # the sampler wrote the twitch as X/Y: the fires are spent
                        got = {i: v for i, v in policy.mouse_targets.items() if float(v) == (mx, my)[i]}
                        if got:
                            mouse_twitch = [float(got.get(0, 0)), float(got.get(1, 0))]
                        for name, (ux, uy) in MOUSE_COLS.items():
                            if key_col[name] in twitch.pending and (0 if ux else 1) in got:
                                twitch.pending.discard(key_col[name])
                                twitch.forced.append(key_col[name])
                twitched = [col_name[c] for c in twitch.forced]
                trapped = True
                if a.twitch_gate == "model":
                    lp_ = getattr(policy, "sampled_logp", None) or []
                    if lp_:
                        recent_surprisal.append(-sum(lp_) / len(lp_))
                        del recent_surprisal[:-13]
                    sure = len(recent_surprisal) == 13 and sum(recent_surprisal) / 13 < 0.20
                    surprised = False
                    if a.dose_file is not None:  # the learner's input-surprise signal, next to the dose file
                        try:
                            surprised = bool(json.loads((a.dose_file.parent / "trap.json").read_text())["surprised"])
                        except (OSError, ValueError, KeyError):
                            surprised = False
                    trapped = sure or surprised
                scale = 1.0
                if a.twitch_gate == "frustration":
                    scale = frust_level + tonic_level
                elif a.twitch_gate == "lc":
                    scale = float((drive_sig or {}).get("lc_scale", 0.0))
                elif a.tonic:
                    scale = tonic_level
                _fire, tired_ = twitch.end_decision(used, now_ - last_decision, charge=trapped, scale=scale)
                tired = [col_name[c] for c in tired_]
                last_decision = now_
            inj = trap_end = own_start = own_end = None
            if a.inject_key:  # the trap test: an environment event, never one of the model's tokens
                now_i = time.perf_counter()
                dt_i, inj_clock = now_i - inj_clock, now_i
                own = {k_ for s_ in action.steps for k_ in s_}
                if trap is None:
                    # The agent's own chat is not play and does not restart the clock (arms with energy in the
                    # actor type T every few seconds: restarting gave them one trap in two hours, 2026-12-14).
                    if own_open is not None:
                        out_ = sorted(own & {"Esc", "Enter"})
                        if out_ or time.time() - own_open[1] > a.trap_timeout:
                            own_end = {"id": own_open[0], "seconds": round(time.time() - own_open[1], 2),
                                       "key": out_[0] if out_ else "timeout"}
                            own_open = None
                    elif a.inject_key in own and in_world(frame):
                        n_own += 1
                        own_open = (n_own, time.time())
                        own_start = n_own
                    else:
                        # Paused or menu time counts too: pausing held the traps off (ENP3: 190 pauses, 9-12
                        # traps vs ENR's 11-19, 2026-12-18). A trap due while paused fires on the return.
                        play_s += dt_i
                        if in_world(frame) and play_s >= a.inject_every:
                            n_traps += 1
                            trap = {"id": n_traps, "t0": time.time(), "n0": n + 1, "decisions": 0}
                            inj = a.inject_key
                            play(Action(steps=[[a.inject_key]] + [[] for _ in range(STEPS - 1)], parsed=True),
                                 frame_time)
                else:
                    trap["decisions"] += 1
                    out_ = sorted(own & {"Esc", "Enter"})
                    timed_out = not out_ and time.time() - trap["t0"] > a.trap_timeout
                    if out_ or timed_out:
                        trap_end = {"id": trap["id"], "seconds": round(time.time() - trap["t0"], 2),
                                    "decisions": trap["decisions"], "key": out_[0] if out_ else "timeout"}
                        trap, play_s = None, 0.0
            play(action, frame_time)
            if trap_end is not None and trap_end["key"] == "timeout":
                play(Action(steps=[["Esc"]] + [[] for _ in range(STEPS - 1)], parsed=True), frame_time)
            n += 1
            parsed += action.parsed
            if saver is not None:
                saver.submit(frame.save, a.replay_dir / f"{n:06d}.jpg", quality=90)
                if energy is not None and a.energy_snapshot_every and n % a.energy_snapshot_every == 0:
                    saver.submit(torch.save, energy.snapshot_states(), a.replay_dir / f"energy_{n:06d}.pt")
                snap_due = a.stream_snapshot_every and n % a.stream_snapshot_every == 0
                if snap_due and stream_pending is not None and not stream_pending.done():
                    # each queued snapshot holds ~100 MiB of GPU memory until written; a slow disk
                    # stacked ~20 of them and ran the 2060 out of memory, so skip while one is pending
                    snap_due, stream_skipped = False, stream_skipped + 1
                if snap_due and hasattr(policy, "decoder"):  # the streaming policy's carried state
                    # copied now (the next decision updates the cache in place), moved and written in the saver
                    snap = {"layers": stream_snapshot(policy.cache, policy.decoder.types), "n": n,
                            "next_pos": policy.next_pos, "kv_len": policy.kv_len, "owed": policy.owed,
                            "sink": policy.sink, "window": policy.window_tokens()}
                    stream_pending = saver.submit(save_stream, snap, a.replay_dir / f"stream_{n:06d}.pt",
                                                  n - a.stream_keep * a.stream_snapshot_every)
            row = {"t": round(time.time(), 3), "n": n, "parsed": action.parsed, "truncated": action.truncated,
                   "text": action.text, "raw": completion, "dropped": action.dropped,
                   "seconds": round(policy.last_seconds, 3), "prompt_tokens": policy.last_prompt_tokens,
                   "prefill_s": round(policy.last_prefill_s, 3), "decode_s": round(policy.last_decode_s, 3),
                   "reused": policy.last_reused, "frame_age": round(frame_age, 3),
                   "query_pool": getattr(policy, "query_pool", 0), "button_filled": executor.filled,
                   "stream_skipped": stream_skipped}
            if bursts is not None:
                row["frust_level"] = round(frust_level, 4)
                if new_burst is not None:
                    row["burst_start"] = new_burst  # one record per burst: id, start, index, amp, trigger
            if a.inject_key:
                if inj is not None:
                    row["injected"] = {"key": inj, "trap": n_traps}  # sent after this decision's frame
                if trap is not None and inj is None:
                    row["trap"] = trap["id"]
                if trap_end is not None:
                    row["trap_end"] = trap_end
                if own_start is not None:
                    row["own_open"] = own_start  # the agent opened chat itself (the willful counterpart of a trap)
                if own_end is not None:
                    row["own_end"] = own_end  # id, seconds, key (Esc/Enter, or timeout: no longer counted)
            if twitch is not None:
                row["twitched"] = twitched  # keys this decision pressed because their column fired
                row["tired"] = tired  # keys the next decision cannot press (held past --twitch-hold-s)
                if a.twitch_gate == "model":
                    row["trapped"] = trapped
                if mouse_twitch is not None:
                    row["mouse_twitch"] = mouse_twitch  # [X, Y] this decision wrote because a mouse column fired
                if a.twitch_gate in ("frustration", "lc") or a.tonic:
                    row["twitch_scale"] = round(scale, 4)
                    if twitched and bursts is not None:
                        row["twitch_burst"] = bursts.active_id(time.time())  # which burst drove this twitch
            if torch.cuda.is_available():  # the actor shares a 6 GB card with the game: watch its headroom
                row["gpu_mib"] = round(torch.cuda.memory_allocated() / 2**20)
                row["gpu_mib_reserved"] = round(torch.cuda.memory_reserved() / 2**20)
                row["gpu_mib_max"] = round(torch.cuda.max_memory_allocated() / 2**20)
            if getattr(policy, "sampled_tokens", None):
                row["sampled"] = list(policy.sampled_tokens)
                row["sampled_logp"] = [round(v, 5) for v in policy.sampled_logp]
            if getattr(policy, "think_tokens", 0):
                row["think_text"] = policy.think_text
                row["thought"] = list(policy.thought_tokens)
                row["thought_logp"] = [round(v, 5) for v in policy.thought_logp]
            if applier is not None:
                row["synced_updates"] = applier.applied_updates
            if lora_applier is not None:
                row["lora_packets"] = lora_applier.packets
                row["lora_matrices"] = lora_applier.applied_matrices
                row["lora_lag"] = lora_applier.lag()
                row["lora_ms"] = round(lora_ms, 2)
                row["lora_unit_ms"] = round(lora_applier.unit_s * 1000, 3)
                row["lora_packet_s"] = round(lora_applier.packet_s, 2)
                row["lora_sweeps"] = lora_applier.sweeps
                if a.weight_return:
                    row["lora_returned"] = lora_applier.returned
            if a.tonic:
                row["tonic_level"] = round(tonic_level, 4)
            if energy is not None:
                row["dose"] = dose if a.intero_dose is None else a.intero_dose
                if a.frustration_wake:
                    row["dose_eff"] = round(row["dose"] * energy.sites[0].wake, 4)  # dose x wake, the dose applied
            if a.intero:
                row["intero_text"] = policy.intero_text
                row["energy_intervened"] = energy.intervened_count()
            elif energy is not None:
                row["energy_forced"] = round(energy.forced_share(), 6)  # share of entries forced this decision
            if a.log:
                with open(a.log, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            if n <= 3 or n % 10 == 0:
                print(json.dumps({k: row[k] for k in ("n", "parsed", "text", "seconds", "prompt_tokens")}), flush=True)
            if getattr(client, "done", False):  # --sim-death-screen: respawned
                if pipelined:
                    time.sleep(0.25)  # the chunk that respawned has been played
                res = {"respawn": client.result, "decisions": n}
                print(json.dumps(res), flush=True)
                if a.log:
                    with open(a.log, "a") as fh:
                        fh.write(json.dumps(res) + "\n")
                break
    except KeyboardInterrupt:
        pass
    finally:
        if lora_applier is not None and a.replay_dir:
            # the actor's merged weights at the end, for the drift check against the learner's
            lora_applier.stop()
            try:
                lora_applier.poll()
                lora_applier.drain()
                names = {lora_applier.live["names"][k] + ".weight" for k in lora_applier.keys} if lora_applier.live else set()
                torch.save({"seq": min(lora_applier.applied_seq.values(), default=0),
                            "weights": {n: lora_applier.params[n].detach().cpu() for n in names}},
                           a.replay_dir.parent / "lora_actor_final.pt")
            except (OSError, RuntimeError, KeyError) as e:
                print(f"lora_actor_final not saved: {e}", flush=True)
        if pipelined:
            time.sleep(0.25)
            executor.stop()
            if a.log and executor.timings:
                with open(a.log.with_suffix(".timing.jsonl"), "w") as fh:
                    for t in executor.timings:
                        fh.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}) + "\n")
        executor.release_all()
        client.set_want_control("human")
        time.sleep(0.5)
        client.stop()
        client.close()
    print(json.dumps({"decisions": n, "parse_rate": round(parsed / max(n, 1), 3),
                      "seconds": round(time.time() - t_start, 1)}), flush=True)


if __name__ == "__main__":
    main()
