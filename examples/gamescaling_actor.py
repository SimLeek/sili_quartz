"""GameScaling-0.8B playing through robonet, learning online (the actor of ENL33FN / EFX_ctl).

Needs, on the same machine: the game, the robonet desktop endpoint and the headless brain with ai_res 16:9
(854x480, the "480p" model input of GameScaling's own Minecraft evaluation); beside it the trainer
(examples/gamescaling_trainer.py) on another GPU. Then:

    python examples/gamescaling_actor.py --device cuda:0 --dtype float16 --seconds 7200 \
        --log RUN/actor.jsonl --replay-dir RUN/replay --dose-file RUN/dose.json \
        --energy-calibration energy_calibration_base.json --energy-rates energy_rates_base.pt

Each decision: the latest frame -> StreamingPolicy (new frame only, a sliding KV window, CUDA-graph decode,
temperature 1, sampling masked to the action format) -> 6 steps of 33 ms through robonet. Pipelined: the next
decision is computed while the current chunk plays, its frame captured so it lands as the chunk ends; reaction
time and the interval between chunks go to LOG.timing.jsonl. One JSON line per decision in LOG.

Online learning: each frame is saved for the trainer (--replay-dir), with the model's carried state every 10th
decision (replay/stream_<n>.pt); the trainer's LoRA adapters are merged in layer by layer in the wait before
each decision (sili_quartz/rl/lora_sync.py), and the merged rows go back so it trains on the weights played.
Energy (sili_quartz/energy/energy_scan.py) runs on every MLP and attention output and on the input neurons, at
the dose the trainer writes to --dose-file. Frustration (the trainer's RUN/drive.json) drives extinction bursts:
twitches on the key and button columns (sili_quartz/rl/twitch.py) and a raised dose over every site.
--inject-key T is the chat-trap test (docs/results/2026-12-13-frustration-twitch.md).
Ctrl+C (or --decisions / --seconds) releases every key and hands control back.

Every other option (random and slow policies, merged-weight sync, thoughts, interoception, output energy, other
twitch gates, tonic drive, mouse twitches, the simulated death screen) is in
history/examples/gamescaling_actor_2026-12-20.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sili_quartz.hardware import check_dtype
from sili_quartz.rl.actor_objective import (apply_calibration, apply_rates, decoder_attn_post, make_energy,
                                            measure_io_means, measure_site_means)
from sili_quartz.rl.continual import load_checkpoint
from sili_quartz.rl.lora_sync import LoraApplier, lora_sync_dir
from sili_quartz.rl.twitch import FrustrationBursts, Twitch
from sili_quartz.streaming.gamescaling import (
    KEY_VOCAB, MINECRAFT_KEYS, MINECRAFT_RULES, MOUSE_BUTTONS, STEPS, TO_ROBONET, Action, ActionGrammar,
    PipelinedExecutor, StreamingPolicy, auto_max_len, build_system_prompt,
)
from sili_quartz.streaming.query_slots import QUERY_POOL
from sili_quartz.streaming.stream_state import snapshot as stream_snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "probes"))
from menu_share import in_world  # noqa: E402  (the HUD test: the trap clock counts only time in the world)

STREAM_EVERY, STREAM_KEEP = 10, 25  # a carried-state snapshot every 10th decision; a ring of the last 25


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
                init: Path | None, max_len: str, reserve_gib: float, query_pool: int) -> StreamingPolicy:
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_dir)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=check_dtype(device, dtype)).to(device).eval()
    if init is not None:
        print(f"init: {load_checkpoint(model, init)} tensors from {init}", flush=True)
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    # the decoder's KV buffer (and so the attention window): a fixed size, or "auto" = what fits this GPU now,
    # minus a reserve (the game shares the 2060)
    n = auto_max_len(model, reserve_gib=reserve_gib) if max_len == "auto" else int(max_len)
    print(f"max_len: {n} ({max_len})", flush=True)
    return StreamingPolicy(model, processor, system, history_len=history, temperature=temperature, max_len=n,
                           query_pool=query_pool)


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--history", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-len", default="8192",
                    help="the decoder's KV buffer in tokens, or auto: what fits the GPU after loading, minus "
                         "--reserve-gib")
    ap.add_argument("--reserve-gib", type=float, default=1.5,
                    help="--max-len auto: GPU memory left free (the game's growth, CUDA graphs, prefill)")
    ap.add_argument("--query-pool", type=int, default=QUERY_POOL,
                    help="action-aware prediction: after each action, one query slot per k x k cell of the "
                         "previous frame's merged patches, where the trainer's predictor reads")
    ap.add_argument("--decisions", type=int, default=0, help="stop after this many (0 = no limit)")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0 = no limit)")
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0, help="the twitches' seed")
    ap.add_argument("--replay-dir", type=Path, required=True,
                    help="RUN/replay: each decision's frame (JPEG) and stream snapshots for the trainer; RUN's name "
                         "finds its adapters (/dev/shm/sq_lora_<RUN>)")
    ap.add_argument("--lora-budget-ms", type=float, default=3.0, help="adapter merge time per decision at least")
    ap.add_argument("--lora-max-share", type=float, default=0.05,
                    help="merge time at most this share of a decision; within it, paced so a full sweep of the model "
                         "fits in one learner step (the decision-rate guarantee)")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from a trainer checkpoint (the trainer must get the same --init)")
    ap.add_argument("--dose-file", type=Path, required=True, help="RUN/dose.json, the dose the trainer writes")
    ap.add_argument("--energy-calibration", type=Path, required=True,
                    help="the learner's per-site calibration (history/tools/energy_calibrate.py), so the actor runs the "
                         "energy the learner trains with")
    ap.add_argument("--energy-rates", type=Path, default=None,
                    help="per-neuron setpoints (history/tools/energy_calibrate.py --rates-out; actor and trainer must match)")
    ap.add_argument("--rate-floor", type=float, default=0.001, help="with --energy-rates: lowest own rate (quantile)")
    ap.add_argument("--rate-ceiling", type=float, default=0.999, help="with --energy-rates: highest own rate (quantile)")
    ap.add_argument("--rate-quantiles", action=argparse.BooleanOptionalAction, default=True,
                    help="--rate-floor and --rate-ceiling are quantile levels of each site's own rates, not rates")
    ap.add_argument("--twitch-rate", type=float, default=10.0,
                    help="key and button columns together fire this many times a minute at full frustration "
                         "(infants in active sleep: ~10)")
    ap.add_argument("--twitch-hold-s", type=float, default=6.0,
                    help="a key held without a break releases first after this many seconds (2 x breaking a log "
                         "by hand, 3 s: Minecraft resets mining progress on release)")
    ap.add_argument("--wake-base", type=float, default=0.002,
                    help="every model site's dose is scaled by BASE + the frustration level (LC arousal as a gain over "
                         "the network, Aston-Jones & Cohen 2005): 0.002 = energy almost only while frustrated")
    ap.add_argument("--inject-key", default=None, choices=("T",),
                    help="trap test: after --inject-every seconds (paused and menu time included; no chat of the "
                         "agent's own open), at the next HUD frame send it through the executor as an environment "
                         "event (never one of the model's tokens); the trap ends at the agent's own Esc or Enter "
                         "(logged: trap_end). The agent's own press of the key in play is logged (own_open)")
    ap.add_argument("--inject-every", type=float, default=180.0)
    ap.add_argument("--trap-timeout", type=float, default=120.0,
                    help="an unescaped trap is closed with an injected Esc after this many seconds (logged as a "
                         "timeout): below the session's 180 s still-screen watchdog, so a trap cannot end the run")
    ap.add_argument("--button-release-steps", type=int, default=2,
                    help="mouse buttons: release a held button only after the model leaves it out of this many "
                         "33 ms steps in a row (2 = ignore gaps shorter than a Minecraft tick, which would reset "
                         "block breaking)")
    a = ap.parse_args()

    policy = load_policy(a.model, a.device, getattr(torch, a.dtype), a.history, a.temperature, a.init,
                         a.max_len, a.reserve_gib, a.query_pool)
    policy.grammar = ActionGrammar(policy.tok, policy.vocab, policy.max_new_tokens)
    # one twitch column per key the agent can press (KEY_VOCAB with a robonet key or mouse button), holding
    # every single-token form of its name; keys written as several tokens cannot be forced in one
    key_col, col_name, forms = {}, {}, {}
    for j, t in enumerate(policy.vocab):
        core = policy.tok.decode([t], skip_special_tokens=False).strip()
        if core in KEY_VOCAB and (core in TO_ROBONET or core in MOUSE_BUTTONS):
            forms.setdefault(core, []).append(j)
    for k_, name in enumerate(sorted(forms)):
        key_col[name], col_name[k_] = k_, name
    twitch = Twitch([forms[col_name[k_]] for k_ in range(len(col_name))], a.twitch_rate, a.twitch_hold_s, seed=a.seed)
    policy.twitch = twitch
    print(json.dumps({"twitch": {"columns": len(col_name), "rate_per_min": a.twitch_rate, "hold_s": a.twitch_hold_s,
                                 "drive_per_s": twitch.drive, "cost_per_s": twitch.cost}}), flush=True)
    client = make_client()
    if not client.connect(timeout_s=180):  # robonet can restart during startup (liveness) on a busy disk
        raise SystemExit("robonet bridge not reachable")
    threading.Thread(target=client.run, daemon=True).start()
    while client.frame is None:
        time.sleep(0.05)
    frame0 = Image.fromarray(client.frame)
    text = policy._render(policy.messages(frame0, turns=[]))
    inputs = policy.processor(text=[text], images=[frame0], return_tensors="pt").to(policy.model.device)
    # measured on the first frame and written for the record; the energy runs on the calibration's means
    mlp_means, attn_means = measure_site_means(policy.model, lambda: policy.model(**inputs))
    io_means = measure_io_means(policy.model, lambda: policy.model(**inputs))
    cal = json.loads(a.energy_calibration.read_text())
    energy = make_energy(policy.model, cal["means"]["mlp"], cal["means"]["attn"], io_means=cal["means"]["io"],
                         n_choice=0, col=0)
    apply_calibration(energy, cal)
    if a.energy_rates is not None:
        clipped = apply_rates(energy, torch.load(a.energy_rates), a.rate_floor, a.rate_ceiling, a.rate_quantiles)
        print(json.dumps({"energy_rates": str(a.energy_rates), "clipped_share": clipped}), flush=True)
    energy.set_dose(cost_scale=0.0, noise_scale=0.0)
    policy.decoder.attn_post = decoder_attn_post(energy, len(mlp_means))
    (a.dose_file.parent / "energy_means.json").write_text(json.dumps({"mlp": mlp_means, "attn": attn_means,
                                                                       "io": io_means}))
    tied = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
    lora_applier = LoraApplier(policy.model, lora_sync_dir(a.replay_dir.parent.name), rounding="compensated",
                               return_weights=True,
                               on_applied=lambda name: policy.decoder.refresh_head() if name in tied else None)

    def lora_budget() -> float:
        floor = a.lora_budget_ms / 1000
        paced = lora_applier.paced_budget(compute_est, lora_applier.packet_s, floor)
        return max(floor, min(paced, a.lora_max_share * compute_est))

    lora_ms = 0.0
    a.replay_dir.mkdir(parents=True, exist_ok=True)
    saver = ThreadPoolExecutor(max_workers=1)
    stream_pending, stream_skipped = None, 0
    dose = 0.0
    executor = PipelinedExecutor(client, button_release_steps=a.button_release_steps)
    client.set_want_control("ai")
    t_start, n, parsed = time.time(), 0, 0
    last_decision = time.perf_counter()
    bursts = FrustrationBursts()
    frust_level, new_burst = 0.0, None
    play_s, trap, n_traps, inj_clock = 0.0, None, 0, time.perf_counter()
    own_open, n_own = None, 0  # the agent's own chat: (id, opened at) while open
    compute_est = 0.3  # running estimate of seconds per decision
    try:
        while (not a.decisions or n < a.decisions) and (not a.seconds or time.time() - t_start < a.seconds):
            # capture the frame late enough that the decision lands when the current chunk ends; merge adapter
            # row blocks in the wait (at least one block, so it never stalls)
            wait = executor.chunk_end - compute_est - time.perf_counter()
            t_m = time.perf_counter()
            lora_applier.step(budget_s=max(lora_budget(), wait - 0.002))
            lora_ms = (time.perf_counter() - t_m) * 1000
            wait -= lora_ms / 1000
            if wait > 0:
                time.sleep(wait)
            if n % 20 == 0 and a.dose_file.exists():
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
            action, completion = policy.act(frame)
            compute_est = 0.8 * compute_est + 0.2 * policy.last_seconds
            try:  # the learner's frustration signal
                drive_sig = json.loads((a.dose_file.parent / "drive.json").read_text())
            except (OSError, ValueError):
                drive_sig = None
            frust_level, new_burst = bursts.update(bool(drive_sig and drive_sig.get("frustrated")), time.time(),
                                                   trigger=drive_sig.get("ema") if drive_sig else None)
            for s_ in energy.sites:  # arousal over every model site
                s_.wake = a.wake_base + frust_level
            energy.set_dose(*energy.mult)
            # step the key columns' energy by this decision's use and time
            now_ = time.perf_counter()
            used: dict[int, float] = {}
            for keys_ in action.steps:
                for k_ in set(keys_):
                    if k_ in key_col:
                        used[key_col[k_]] = used.get(key_col[k_], 0.0) + 1.0 / len(action.steps)
            twitched = [col_name[c] for c in twitch.forced]
            scale = frust_level
            _fire, tired_ = twitch.end_decision(used, now_ - last_decision, charge=True, scale=scale)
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
                            executor.submit(Action(steps=[[a.inject_key]] + [[] for _ in range(STEPS - 1)],
                                                   parsed=True), frame_time)
                else:
                    trap["decisions"] += 1
                    out_ = sorted(own & {"Esc", "Enter"})
                    timed_out = not out_ and time.time() - trap["t0"] > a.trap_timeout
                    if out_ or timed_out:
                        trap_end = {"id": trap["id"], "seconds": round(time.time() - trap["t0"], 2),
                                    "decisions": trap["decisions"], "key": out_[0] if out_ else "timeout"}
                        trap, play_s = None, 0.0
            executor.submit(action, frame_time)
            if trap_end is not None and trap_end["key"] == "timeout":
                executor.submit(Action(steps=[["Esc"]] + [[] for _ in range(STEPS - 1)], parsed=True), frame_time)
            n += 1
            parsed += action.parsed
            saver.submit(frame.save, a.replay_dir / f"{n:06d}.jpg", quality=90)
            snap_due = n % STREAM_EVERY == 0
            if snap_due and stream_pending is not None and not stream_pending.done():
                # each queued snapshot holds ~100 MiB of GPU memory until written; a slow disk stacked ~20 of
                # them and ran the 2060 out of memory, so skip while one is pending
                snap_due, stream_skipped = False, stream_skipped + 1
            if snap_due:  # the carried state, copied now (the next decision updates the cache in place)
                snap = {"layers": stream_snapshot(policy.cache, policy.decoder.types), "n": n,
                        "next_pos": policy.next_pos, "kv_len": policy.kv_len, "owed": policy.owed,
                        "sink": policy.sink, "window": policy.window_tokens()}
                stream_pending = saver.submit(save_stream, snap, a.replay_dir / f"stream_{n:06d}.pt",
                                              n - STREAM_KEEP * STREAM_EVERY)
            row = {"t": round(time.time(), 3), "n": n, "parsed": action.parsed, "truncated": action.truncated,
                   "text": action.text, "raw": completion, "dropped": action.dropped,
                   "seconds": round(policy.last_seconds, 3), "prompt_tokens": policy.last_prompt_tokens,
                   "prefill_s": round(policy.last_prefill_s, 3), "decode_s": round(policy.last_decode_s, 3),
                   "reused": policy.last_reused, "frame_age": round(frame_age, 3),
                   "query_pool": policy.query_pool, "button_filled": executor.filled,
                   "stream_skipped": stream_skipped, "frust_level": round(frust_level, 4)}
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
            row["twitched"] = twitched  # keys this decision pressed because their column fired
            row["tired"] = tired  # keys the next decision cannot press (held past --twitch-hold-s)
            row["twitch_scale"] = round(scale, 4)
            if twitched:
                row["twitch_burst"] = bursts.active_id(time.time())  # which burst drove this twitch
            if torch.cuda.is_available():  # the actor shares a 6 GB card with the game: watch its headroom
                row["gpu_mib"] = round(torch.cuda.memory_allocated() / 2**20)
                row["gpu_mib_reserved"] = round(torch.cuda.memory_reserved() / 2**20)
                row["gpu_mib_max"] = round(torch.cuda.max_memory_allocated() / 2**20)
            if getattr(policy, "sampled_tokens", None):
                row["sampled"] = list(policy.sampled_tokens)
                row["sampled_logp"] = [round(v, 5) for v in policy.sampled_logp]
            row.update({"lora_packets": lora_applier.packets, "lora_matrices": lora_applier.applied_matrices,
                        "lora_lag": lora_applier.lag(), "lora_ms": round(lora_ms, 2),
                        "lora_unit_ms": round(lora_applier.unit_s * 1000, 3),
                        "lora_packet_s": round(lora_applier.packet_s, 2), "lora_sweeps": lora_applier.sweeps,
                        "lora_returned": lora_applier.returned})
            row["dose"] = dose
            row["dose_eff"] = round(dose * energy.sites[0].wake, 4)  # dose x wake, the dose applied
            row["energy_forced"] = round(energy.forced_share(), 6)  # share of entries forced this decision
            if a.log:
                with open(a.log, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
            if n <= 3 or n % 10 == 0:
                print(json.dumps({k: row[k] for k in ("n", "parsed", "text", "seconds", "prompt_tokens")}), flush=True)
            if getattr(client, "done", False):  # a stand-in screen that ends the run (tests)
                time.sleep(0.25)
                break
    except KeyboardInterrupt:
        pass
    finally:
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
