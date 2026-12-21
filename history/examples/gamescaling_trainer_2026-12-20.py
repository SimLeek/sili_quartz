"""Asynchronous trainer for the live GameScaling actor (track A, A.9-A.11).

Runs beside `gamescaling_actor.py --replay-dir RUN/replay --sync-dir RUN/sync`
on another GPU (the P40). Each step:
1. picks a window of `--window` consecutive decisions from the last
   `--recent` decisions of the actor's log (frames from RUN/replay);
2. renders them as the actor's conversation (system; user frame, assistant
   action, ...), runs the fp32 model with continual LoRA on every Linear and
   direct training of every other parameter (sili_quartz/continual.py), with
   energy at the actor's dose (sili_quartz/energy_scan.py);
3. loss = - w_rep * I(past; future)          (representation term, gaussian_bc; 0 in current runs)
          + w_pg * PPO clipped surrogate        (behaviour term: per-token ratio
                                               to the actor's sampling log-prob,
                                               clipped to 1 +- eps; reward below)
          + lambda * relu(floor - PR) / floor (health; PR of the centre block)
          [+ the self-prediction loss for A1+self]
          [+ w_tether * the next-input predictor (--tether tokens): 1x1 x depth
           columns; per image patch, the average of the first chunk's layer
           outputs on frame t predicts the chunk's input at that patch on
           frame t+1, raw, relative to copy; own lr with --lr-tether]
          [+ lambda_in * the input-share band (--health pr+in): how much of
           each chunk's output still points along its input; below its floor
           the energy dose is scaled down by share / floor]
          [+ energy's setpoint error (--energy-reactivity), injected as a gradient]
   reward (--reward): mi (the arm's pointwise MI), energy (--energy-reward share |
          setpoint), episodic (novelty of layer --novelty-layer against a rolling
          memory), rnd (random network distillation), surprise / noop_dev (the query
          slots' prediction error on the credited frame, after the real action / the idle
          action), or a combination; --critic adds a value head (scalar or vector);
   log pi is over the actor's own restricted action vocabulary;
4. every `--merge-every` steps: merge the adapters into the weights, write a
   sync packet (exact fp16 diffs) and the dose for the actor (dose.json).

Arms (--arm): A1, A1-act, A1+self, A1-lam, A1+bored, A2, A3.
Dose (--dose): dual (lambda, the default), fixed:<x>, none.
The replay is recent play from slightly older weights; the PPO ratio is
taken against the log-prob the actor actually sampled with (logged per
token), so the clip bounds how far each update moves from the policy that
played.

    python examples/gamescaling_trainer.py --run ~/runs/a1_x --arm A1 --seconds 7200

Options of methods that lost (global/head/column/chunk tethers, MLP-unit or bank-normed
columns, the output tether, split layers, Clip-Cov / KL-Cov, the action-entropy guard,
the empowerment reward) are in history/examples/gamescaling_trainer.py, for old nodes.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import random
import time
from pathlib import Path

import torch
from PIL import Image

from sili_quartz.rl.actor_objective import (
    Boredom, Dual, EpisodicNovelty, RNDNovelty, RewardMix, PerTokenTether, SelfPredictor, energy_drive,
    apply_calibration, apply_rates, setpoint_site_weights, choice_columns, image_runs, input_share, make_energy, measure_io_means,
    measure_site_means,
    output_energy, participation_ratio, turn_positions,
)
from sili_quartz.energy.energy import PRECISION_DEFAULT, REACTIVITY_DEFAULT, REACTIVITY_MAX
from sili_quartz.history.predictive_info import PredictiveInfo
from sili_quartz.rl.critic import WarmCritic
from sili_quartz.rl.step_meter import SAMPLE_TOKENS, StepMeter, energy_site_producers
from sili_quartz.rl.continual import (
    ContinualLoRA, RowNormBand, WeightSync, direct_params, held_graph, load_checkpoint, reset_adam_state, sync_tensors,
    target_linears,
)
from sili_quartz.streaming.gamescaling import (
    ACTION_END, MINECRAFT_KEYS, MINECRAFT_RULES, NOOP_TEXT, USER_TEXT, ActionGrammar, action_prefix_state,
    action_vocab, masked_log_probs, build_system_prompt, reasoning_probe, thought_vocab,
    PREFILL_DIRECT, PREFILL_REASONING, THINK_AFTER_END, THINK_CLOSE, THINK_OPEN,
)
from sili_quartz.streaming.stream_state import allow_checkpointed_cache, stream_window, turn_text

THINK_ID, NEWLINE_ID = 248068, 198  # "<think>", "\n" (GameScaling / Qwen3.5 tokenizer)

CENTRE, REGION_A, REGION_B = 13, 7, 19  # hidden_states index = layer index + 1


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
    ap.add_argument("--arm", default="A1", choices=list(PredictiveInfo.PAST))
    ap.add_argument("--dose", default="dual", help="dual | fixed:<x> | none")
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--recent", type=int, default=600, help="sample windows from the last N decisions")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5, help="LoRA adapters")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient norm clip")
    ap.add_argument("--ppo-eps", type=float, default=0.2, help="PPO ratio clip")
    ap.add_argument("--checkpoint-every", type=float, default=1800.0, help="seconds between full checkpoints")
    ap.add_argument("--lr-direct", type=float, default=1e-5, help="norms, gates, biases, ...")
    ap.add_argument("--freeze-visual", action="store_true",
                    help="no adapters or direct updates in the vision tower: the image embeddings (chunk 1's "
                         "next-input target) stay fixed, so the tether cannot make frames predictable by making "
                         "them all look alike (it did at lr 1e-3, energy off)")
    ap.add_argument("--w-rep", type=float, default=1.0)
    ap.add_argument("--w-pg", type=float, default=1.0)
    ap.add_argument("--w-health", type=float, default=1.0)
    ap.add_argument("--actor-dose", type=float, default=None,
                    help="dose written for the actor (default: the trainer's own). 0 = energy only in training: "
                         "the weights train under energy and the actor plays clean, as energy was designed")
    ap.add_argument("--energy-col", type=int, default=0,
                    help="column-averaged energy: average energy's change to each neuron's output over columns "
                         "of N contiguous neurons (actor and trainer must match; 0 = per neuron)")
    ap.add_argument("--energy-io-side", choices=("both", "in"), default="both",
                    help="with --energy-io: both = input and output neurons; in = input neurons only, no energy "
                         "on the action choice (actor and trainer must match)")
    ap.add_argument("--credit-lag", type=int, default=0,
                    help="train turn t's action on the reward (and, --per-turn, the critic transition) t+K -> t+K+1 "
                         "instead of t -> t+1. The actor is pipelined: frame t+1 is captured before action t "
                         "has played out, so the first frame action t can change is t+2 (K = 1; a frame "
                         "change correlates with the previous decision's action, 2026-12-11). Holds K more "
                         "turns' graphs between steps")
    ap.add_argument("--drive-signal", default="none",
                    help="none, frustration, lc, or both comma-separated (frustration,lc: phasic bursts and the "
                         "tonic level together). --per-turn: write RUN/drive.json for the actor's --twitch-gate "
                         "frustration|lc and --tonic. frustration "
                         "(extinction bursts): the critic predicts (explained variance > 0.5: frustration needs a "
                         "learned expectation, Amsel & Ward 1965) and a 10-step average of its advantage is below "
                         "-0.69, 3 noise standard deviations of that average on unit-variance advantages "
                         "(sqrt(0.1 / 1.9) = 0.23). lc (Aston-Jones & Cohen 2005 tonic mode): scale = "
                         "(E0 - engagement) / E0 clipped to [0, 1], engagement from learning progress of the "
                         "self-predictor over 10 and 100 steps (needs --reward ...,progress)")
    ap.add_argument("--trap-signal", action="store_true",
                    help="--per-turn with a tether: write RUN/trap.json for the actor's --twitch-gate model. surprised: "
                         "the mean tether error over the last 13 steps is above 3.5 x its median over the run so far "
                         "(3.5 = the 95th percentile of that window mean in play over its median, 5.05 / 1.44, measured "
                         "on 10 runs: it flags 5%% of play windows and 33%% of menu traps)")
    ap.add_argument("--progress-gamma", type=float, default=None,
                    help="--reward ...,progress with the scalar --critic: the learning-progress reward gets its own "
                         "critic head with this discount instead of joining the reward mix. Learning progress costs "
                         "before it pays (bend_proofs/learning_progress), so its horizon 1/(1 - gamma) should be at "
                         "least the self-predictor's learning time (critic + predictor arm)")
    ap.add_argument("--wake-from-prediction", action="store_true",
                    help="--per-turn with a tether: arousal from input prediction error. Every non-input energy "
                         "site's dose is scaled by the last turn's tether error over its running mean (window: "
                         "the critic's horizon, 1 / (1 - --critic-gamma) turns), clipped to [0.5, 2]; the "
                         "input sites keep their own dose")
    ap.add_argument("--energy-calibration", type=Path, default=None,
                    help="tools/energy_calibrate.py output: per-site drive multiplier, decay divisor and cost "
                         "multiplier, and the site means they were measured against (used instead of the "
                         "actor's energy_means.json)")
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
    ap.add_argument("--energy-io", action="store_true",
                    help="energy also on the input neurons (token embeddings, vision merger) and the output "
                         "neurons (action-choice probabilities); the actor must run with --energy-io too")
    ap.add_argument("--health", choices=("pr", "pr+in"), default="pr",
                    help="pr+act: also hold the action entropy between 0.8x and 1/0.8x its early value "
                         "(second dual, two-sided; a direct loss on output randomness, superseded); "
                         "+in: the input-share band")
    ap.add_argument("--query-pool", type=int, default=None,
                    help="action-aware prediction (sili_quartz/streaming/query_slots.py): the window holds, after "
                         "each action, one query slot per k x k cell of the previous frame, and the predictor reads "
                         "its column there (it sees the action) against the next frame pooled the same way. "
                         "Default: the actor's (its rows log query_pool), so the trainer's window matches the "
                         "stream the actor played in; give it to train slots on a replay made without them")
    ap.add_argument("--online", action="store_true",
                    help="online learning: every step trains on the newest window of play (the actor's latest "
                         "decisions), never an older one from the replay; waits for new decisions when it has "
                         "caught up. Use with --lora-sync so each step's update reaches the actor right away")
    ap.add_argument("--per-turn", action=argparse.BooleanOptionalAction, default=True,
                    help="(default; --no-per-turn = window replay) online learner, one turn per step: "
                         "carries the actor's stream itself (from the actor's "
                         "stream snapshots, its --stream-snapshot-every), trains turn t when turn t+1 arrives "
                         "(t's forward with the graph, t+1's without: the next frame, energy and value are t's "
                         "targets), one backward and optimizer step per turn, no window replay; jumps to a newer "
                         "actor snapshot when it falls behind")
    ap.add_argument("--lora-sync", action="store_true",
                    help="send the LoRA adapters (fp32) and the directly trained parameters to the actor after every "
                         "step through /dev/shm (sili_quartz/rl/lora_sync.py); the actor (its --lora-sync) merges "
                         "them layer by layer in its idle time, keeping its decision rate. Replaces the merged-weight "
                         "packets (--sync-dir) sent every --merge-every steps")
    ap.add_argument("--weight-return", action="store_true",
                    help="--lora-sync: take the actor's played weights back (row blocks, fp16, as it merges them; its "
                         "--weight-return) and set the base under the adapters from them between steps, so the "
                         "adapters train on exactly the weights the actor plays; logs the correction (= drift)")
    ap.add_argument("--stream-state", action="store_true",
                    help="start each window from the actor's saved carried state (needs the actor's "
                         "--stream-snapshot-every): the window is the exact token stream the actor fed after the "
                         "snapshot, so the Gated DeltaNet state and the attention KV window are trained as read, "
                         "not from zero (no credit across windows: the saved state is a constant)")
    ap.add_argument("--grammar", action="store_true",
                    help="the actor sampled under the action-format mask: apply the same mask to log pi and "
                         "the entropy")
    ap.add_argument("--tether", choices=("none", "tokens"), default="none",
                    help="input tether: the centre state after acting predicts the next frame's input "
                         "(head: linear readout; col: neural columns, each column's average matches one value)")
    ap.add_argument("--w-tether", type=float, default=1.0)
    ap.add_argument("--energy-reactivity", type=float, default=REACTIVITY_DEFAULT,
                    help="energy's setpoint error, per token (energy.REACTIVITY_DEFAULT): each energy neuron's "
                         "|activation| gets gradient toward keeping its energy at the setpoint (1.0): up when it is "
                         "too quiet, down when too busy. Averaged over the window's tokens, so the old (summed) "
                         "value x tokens is this one: B1c's 1e-5 over ~2,700 tokens = 0.027. 0 = off (the forward "
                         "perturbation only). Added once, in the policy's backward (also with --lr-tether)")
    ap.add_argument("--step-trust", type=float, default=0.0,
                    help="trust region on each energy site's step: an adapter step that moves the site's "
                         "operating point by more than this x its spread over the step's tokens (median over "
                         "neurons of |dz| / std z, logged as dz_*) is scaled back to it; 0 = measure only. "
                         "The sim kept layers open at <= ~0.07 and closed them at >= ~0.1 at any setpoint "
                         "strength (docs/results/2026-12-08-setpoint-lr.md); the direction is untouched")
    ap.add_argument("--energy-precision", type=float, default=PRECISION_DEFAULT,
                    help="weight of both energy KLs (population and per-unit, energy.PRECISION_DEFAULT): duplicate "
                         "neurons that co-fire, and copies of frequent features. Soft count per site, scaled to the "
                         "site's mean activity, density measured on the site's first call. 0 = off")
    ap.add_argument("--energy-unit-precision", type=float, default=None,
                    help="weight of the per-unit KL alone (default: --energy-precision, both KLs at one weight); "
                         "with --energy-precision 0 this is the per-unit-only arm, and 0 here the population-only arm")
    ap.add_argument("--energy-reactivity-limit", type=float, default=REACTIVITY_MAX,
                    help="raise if --energy-reactivity exceeds this (0 = no limit, for ablations); warns above "
                         "energy.REACTIVITY_WARN. In the duplicates sim the code collapsed above ~0.3 at every window "
                         "length, best ~0.03 (docs/results/2026-12-08-setpoint-vs-kl.md)")
    ap.add_argument("--energy-wake", type=float, default=1e-2,
                    help="energy's wake gradient (energy.WAKE_GRADIENT): a forced-fired neuron outputs a constant, so "
                         "this gives it exactly this gradient (random fixed sign) so firing can teach it; 0 = off. "
                         "Sim: steadies training at high lr, ~no effect at normal lr (docs/results/2026-12-08-capacity.md)")
    ap.add_argument("--lr-tether", type=float, default=None,
                    help="give the tether its own AdamW over the same adapters at this lr (direct params at "
                         "lr/5), stepped from the tether's own gradient; the policy's optimizer keeps --lr. "
                         "One optimizer cannot do this: Adam caps each parameter's step near its lr, so "
                         "weighting a loss only changes its share of that step. Costs a second backward")
    ap.add_argument("--tether-precond", choices=("adam", "shared"), default="shared",
                    help="with --lr-tether: adam = a second AdamW (its own m, v: one more optimizer state); "
                         "shared = no new state, step lr * g / (max(sqrt(v), |g|) + eps) with v the policy "
                         "optimizer's bias-corrected second moment: at most a sign step per element")
    ap.add_argument("--tether-weight", choices=("change", "uniform"), default="change",
                    help="--tether tokens: weight each token's error by how much it changed between frames "
                         "(plus a floor), or uniformly")
    ap.add_argument("--tether-chunk", type=int, default=4,
                    help="layers per chunk for --tether chunks and the input-share guard")
    ap.add_argument("--tether-chunks", type=int, default=None,
                    help="tether only the first N chunks, counting from the input side (default all); the "
                         "chunks nearest the output are left to the policy")
    ap.add_argument("--renorm", action="store_true",
                    help="amortized magnitude health: after each merge, rescale rows of 1/8 of the Linears "
                         "back into [0.8, 1.25] x their starting norms")
    ap.add_argument("--reward", default="mi",
                    help="PPO reward: mi | empower | energy | episodic | rnd, or a comma-separated combination of "
                         "energy, episodic, rnd, progress, surprise and noop_dev (each standardized by its own running "
                         "statistics, then summed). progress: learning progress of a self-predictor (SelfPredictor; "
                         "bend_proofs/learning_progress). surprise (per-turn, query slots): 0.5 sum (T - P)^2 / v on "
                         "the credited frame, P the slots' column prediction, v its running per-cell residual "
                         "variance. noop_dev: the same with P from a second forward with the credited action "
                         "replaced by the idle action, through the tethered layers only "
                         "(docs/results/2026-12-15-trap-ranking.md). "
                         "mi: the pointwise MI of the arm; empower: state empowerment (needs --tether chunks); "
                         "or energy curiosity: the drive reduction D(frame k) - D(frame k+1), D = share of the "
                         "input-side neurons energy forced or shut off on the frame (needs a fixed dose > 0)")
    ap.add_argument("--reward-sites", choices=("layers", "input"), default="layers",
                    help="--reward energy: read the drive from the first --reward-layers layers, or from the input "
                         "neurons only (token embeddings, vision merger; needs --energy-io)")
    ap.add_argument("--novelty-layer", type=int, default=12,
                    help="--reward episodic|rnd: the frame representation is this layer's state averaged over the "
                         "frame's image tokens (detached)")
    ap.add_argument("--critic", action="store_true",
                    help="a value head on the user turn's last hidden state (after the energy reading, with "
                         "--intero), detached from the model: advantage = r + gamma V(next) - V instead of the "
                         "per-position baseline; trained toward that TD target")
    ap.add_argument("--critic-gamma", type=float, default=0.9)
    ap.add_argument("--noop-dev-floor", choices=("none", "mean"), default="none",
                    help="--reward ...,noop_dev: floor each cell's residual variance (the divisor) at the frame's mean "
                         "variance, so a cell the slots predict almost perfectly (HUD, sky) cannot make one change "
                         "worth ~1e4 (docs/results/2026-12-20-energy-actor-combos.md)")
    ap.add_argument("--critic-effect", action="store_true",
                    help="--reward ...,noop_dev with the scalar --critic: the effect reward gets its own critic head "
                         "(own value, advantage normalisation and explained-variance blend) instead of joining the "
                         "reward mix; its advantage is added to the others")
    ap.add_argument("--critic-pred", action="store_true",
                    help="--critic (scalar): a second head for the predictor's skill per turn (copy error minus the "
                         "column's on the transition the action led to, from the tether: 0 on a still screen); its "
                         "advantage is added to the energy one, so both train the actor (sili_quartz/rl/critic.py)")
    ap.add_argument("--critic-reads", choices=("context", "energy"), default="context",
                    help="context: the critic reads only the hidden state (the energy reading reaches it only "
                         "if the actor puts it in context, --intero); energy: the head also gets the 8 layer "
                         "groups' setpoint distances as input features, so the critic sees the energy reading "
                         "while the policy does not (run the actor without --intero; needs --energy-reward setpoint)")
    ap.add_argument("--critic-groups", type=int, choices=(8, 24, 48), default=8,
                    help="--critic-kind vector: resolution of the predicted energy reading: 8 layer groups, "
                         "24 layers, or 48 sites (each layer's MLP and attention separately)")
    ap.add_argument("--critic-kind", choices=("scalar", "vector"), default="scalar",
                    help="scalar: V(s) of the reward; vector: the head predicts the whole energy reading (the 8 "
                         "layer groups' setpoint distances) as one continuous output, TD per group toward "
                         "g(t+1) + gamma V(s'); the advantage is minus the middle-weighted mean TD error (needs "
                         "--energy-reward setpoint). A step toward a critic answering in a few neuralese tokens")
    ap.add_argument("--energy-reward", choices=("share", "setpoint"), default="share",
                    help="--reward energy: share = the share of neurons energy forced or shut off (older); "
                         "setpoint = energy neurons' mean distance from their setpoint, over every layer's "
                         "MLP and attention sites weighted by --setpoint-weights (the reward is its reduction)")
    ap.add_argument("--setpoint-weights", choices=("middle", "depth", "uniform"), default="middle",
                    help="--energy-reward setpoint: layer weights (middle = the abstract middle layers most)")
    ap.add_argument("--reward-layers", type=int, default=12,
                    help="--reward energy: the first N layers' MLP and attention sites are the input side")
    ap.add_argument("--init", type=Path, default=None,
                    help="start from a trainer checkpoint, e.g. a previous run's last; the actor needs the same "
                         "--init. The health anchors (row-norm band, floors) are measured from these weights")
    ap.add_argument("--merge-every", type=int, default=None,
                    help="steps between LoRA merges (each resets the adapters' Adam state); default 8 windows, "
                         "or with --per-turn the same transitions: 8 x (window - 1) turns")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-every", type=float, default=300.0,
                    help="seconds between reasoning probes of the trained weights (0 = off)")
    ap.add_argument("--probe-samples", type=int, default=6)
    a = ap.parse_args()
    if a.merge_every is None:
        a.merge_every = 8 * (a.window - 1) if a.per_turn else 8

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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    vocab = torch.tensor(action_vocab(tok), device=a.device)
    vocab_index = torch.full((len(tok),), -1, dtype=torch.long, device=a.device)
    vocab_index[vocab] = torch.arange(len(vocab), device=a.device)
    think_vocab = torch.tensor(thought_vocab(tok), device=a.device)  # what a short thought may sample from
    think_index = torch.full((len(tok),), -1, dtype=torch.long, device=a.device)
    think_index[think_vocab] = torch.arange(len(think_vocab), device=a.device)
    grammar = ActionGrammar(tok, vocab.tolist()) if a.grammar else None
    stream_text = None  # the per-turn stream text; set from the first rows (it depends on thoughts)
    if a.stream_state:
        allow_checkpointed_cache(model)
        enc_ = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
        think_ids = {"open": enc_(THINK_OPEN), "close": enc_(THINK_CLOSE), "after_end": enc_(THINK_AFTER_END),
                     "end": tok.convert_tokens_to_ids("</think>")}
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)

    linears = target_linears(model)
    if a.freeze_visual:
        linears = {n: m for n, m in linears.items() if not n.startswith("model.visual.")}
    lora = ContinualLoRA(linears, rank=a.rank, seed=a.seed)
    direct = direct_params(model, linears)
    if a.freeze_visual:
        direct = {n: p for n, p in direct.items() if not n.startswith("model.visual.")}
    for p in direct.values():
        p.requires_grad_(True)
    pi = PredictiveInfo(a.arm).to(a.device)
    n_layers = len(model.model.language_model.layers)
    # 1x1 x depth columns, raw (no standardization): the only tether in use; the others are in
    # history/examples/gamescaling_trainer.py
    tether = (PerTokenTether(n_layers, chunk=a.tether_chunk, n_tethered=a.tether_chunks, weight=a.tether_weight,
                             col_size=1, d_model=model.config.text_config.hidden_size, seed=a.seed,
                             norm="none", scale_calls=a.window - 1 if a.per_turn else 1).to(a.device)
              if a.tether == "tokens" else None)
    band = RowNormBand(linears) if a.renorm else None
    drive_base: dict[int, tuple[int, float]] = {}  # frame position -> (count, sum of drive reductions)
    drives_set = set(a.reward.split(","))
    assert drives_set <= {"mi", "energy", "episodic", "rnd", "progress", "surprise", "noop_dev"}, \
        f"unknown --reward {a.reward}"
    assert len(drives_set) == 1 or drives_set <= {"energy", "episodic", "rnd", "progress", "surprise", "noop_dev"}, \
        "combine only energy, episodic, rnd, progress, surprise, noop_dev"
    mix = RewardMix()
    episodic = EpisodicNovelty() if "episodic" in drives_set else None
    rnd = RNDNovelty(d=model.config.text_config.hidden_size, seed=a.seed).to(a.device) if "rnd" in drives_set else None
    selfpred = None
    if "progress" in drives_set:
        assert a.per_turn, "--reward progress: the per-turn learner"
        from sili_quartz.energy.controllers import ProgressMeter

        selfpred = SelfPredictor(model.config.text_config.hidden_size, len(model.model.language_model.layers),
                                 seed=a.seed).to(a.device)
        progress_meter = ProgressMeter(windows=(int(round(1.0 / (1.0 - a.critic_gamma))),))
    image_token = model.config.image_token_id
    query = None  # QuerySlots, set once the actor's rows say which cell size it used
    grid_of: dict = {}  # frame size -> image_grid_thw row
    critic_in = model.config.text_config.hidden_size + (8 if a.critic_reads == "energy" else 0)
    # scalar: WarmCritic (warm-up, kept best version, blended in by explained variance; heads energy and,
    # with --critic-pred, the predictor's skill); vector: the per-group head as before
    assert not (a.critic_pred and a.critic_kind == "vector"), "--critic-pred needs the scalar critic"
    if a.critic and a.critic_kind == "scalar":
        progress_head = a.progress_gamma is not None and "progress" in drives_set
        assert not a.critic_effect or ("noop_dev" in drives_set and a.per_turn), \
            "--critic-effect: --reward ...,noop_dev, the per-turn learner"
        critic = WarmCritic(critic_in, ["energy"] + (["pred"] if a.critic_pred else []) + (["progress"] if progress_head else [])
                            + (["effect"] if a.critic_effect else []),
                            a.critic_gamma, gammas={"progress": a.progress_gamma} if progress_head else None).to(a.device)
    else:
        critic = torch.nn.Linear(critic_in, a.critic_groups).to(a.device) if a.critic else None
    if a.critic and a.critic_reads == "energy":
        assert a.energy_reward == "setpoint", "--critic-reads energy reads the setpoint distances"
    if a.critic and a.critic_kind == "vector":
        assert a.energy_reward == "setpoint", "--critic-kind vector predicts the setpoint distances"
    opt = torch.optim.AdamW([
        {"params": list(lora.parameters()), "lr": a.lr},
        {"params": list(direct.values()), "lr": a.lr_direct, "weight_decay": 0.0},
        {"params": list(pi.parameters()) + (list(tether.parameters()) if tether else [])
         + (list(rnd.predictor.parameters()) if rnd is not None else [])
         + (list(critic.parameters()) if critic is not None else []), "lr": 1e-3},
    ])
    opt_t = None
    tether_params = (list(lora.parameters()) + list(direct.values())) if a.lr_tether is not None else []
    tether_lr = {id(p): a.lr_tether for p in lora.parameters()} | {id(p): (a.lr_tether or 0) / 5 for p in direct.values()}
    if a.lr_tether is not None and a.tether_precond == "adam":
        opt_t = torch.optim.AdamW([
            {"params": list(lora.parameters()), "lr": a.lr_tether, "weight_decay": 0.0},
            {"params": list(direct.values()), "lr": a.lr_tether / 5, "weight_decay": 0.0},
        ])
    # --lora-sync sends adapters instead (and skips this fp16 copy of every synced weight)
    synced_tensors = sync_tensors(linears, direct)  # what checkpoints hold: the merged weights + direct params
    sync = None if a.lora_sync else WeightSync(synced_tensors, run / "sync")
    dual = Dual(enabled=a.arm != "A1-lam")
    bored = Boredom() if a.arm == "A1+bored" else None
    dual_in = Dual(enabled=a.health == "pr+in" and a.arm != "A1-lam", two_sided=True)
    share_now = [1.0]

    def dose_now() -> float:
        if a.dose == "none" or a.arm == "A1-lam":
            return 0.0
        if a.dose.startswith("fixed:"):
            return float(a.dose.split(":")[1])
        d = dual.lam + (bored.extra if bored else 0.0)
        if dual_in.enabled and dual_in.floor:
            d *= min(1.0, share_now[0] / dual_in.floor)  # less dreaming while the input share is low
        return d

    def window_inputs(rows: list[dict]):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        prev = None
        for r in rows:
            img = Image.open(replay / f"{r['n']:06d}.jpg").convert("RGB")
            # an interoception run logs the energy reading it showed after this frame: render it the same way
            extra = [{"type": "text", "text": r["intero_text"]}] if r.get("intero_text") else []
            # action-aware prediction: the previous frame's query slots open this turn, as in the actor's stream
            slots = ""
            if query is not None and prev is not None:
                if prev.size not in grid_of:
                    grid_of[prev.size] = proc.image_processor(images=[prev], return_tensors="pt")["image_grid_thw"][0].tolist()
                slots = query.text(grid_of[prev.size])
            msgs.append({"role": "user", "content": [{"type": "text", "text": slots + USER_TEXT},
                                                     {"type": "image", "image": img}] + extra})
            prev = img
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    # wait for the actor's first windows
    while len(read_rows(run / "actor.jsonl", replay)) < a.window + 1:
        time.sleep(2)
    q_pool = a.query_pool if a.query_pool is not None else int(read_rows(run / "actor.jsonl", replay)[-1].get("query_pool", 0))
    if q_pool:
        assert not a.stream_state, "--stream-state with query slots: the window's first slots come from a frame before it"
        from sili_quartz.streaming.query_slots import QuerySlots

        query = QuerySlots(model, tok, q_pool)
    # the actor measures the energy site means; use the same ones so a dose means the same
    means_path = run / "energy_means.json"
    for _ in range(60):
        if means_path.exists():
            break
        time.sleep(2)
    if means_path.exists():
        m = json.loads(means_path.read_text())
        mlp_means, attn_means, io_means = m["mlp"], m["attn"], m.get("io")
        if a.energy_io and io_means is None:
            # an actor from before 2026-12-11 wrote no input means; without them make_energy builds no
            # input sites and --energy-io does nothing. Measure them here as the fallback below does.
            rows = read_rows(run / "actor.jsonl", replay)
            first = window_inputs(rows[-a.window:])
            with torch.no_grad():
                io_means = measure_io_means(model, lambda: model(**first, logits_to_keep=1))
            print(json.dumps({"energy_io_means": "measured by the trainer (none in energy_means.json)",
                              "io": io_means}), flush=True)
    else:
        rows = read_rows(run / "actor.jsonl", replay)
        first = window_inputs(rows[-a.window:])
        with torch.no_grad():
            mlp_means, attn_means = measure_site_means(model, lambda: model(**first, logits_to_keep=1))
            io_means = measure_io_means(model, lambda: model(**first, logits_to_keep=1)) if a.energy_io else None
    cal = None
    if a.energy_calibration is not None:
        cal = json.loads(a.energy_calibration.read_text())
        mlp_means, attn_means = cal["means"]["mlp"], cal["means"]["attn"]
        io_means = cal["means"]["io"]
    cols = choice_columns(tok, vocab.tolist()) if a.energy_io and a.energy_io_side == "both" else []
    if "energy" in drives_set:
        assert a.dose.startswith("fixed:") and float(a.dose.split(":")[1]) > 0, "--reward energy needs --dose fixed:x"
    cols_t = torch.tensor(cols, device=a.device)
    energy = make_energy(model, mlp_means, attn_means, io_means=io_means if a.energy_io else None,
                         n_choice=len(cols), col=a.energy_col)
    assert not a.energy_io or len(energy.sites) >= 2 * len(mlp_means) + 2, \
        "--energy-io but no input-site energy was built (no input means)"
    drive_sigs = set(a.drive_signal.split(",")) - {"none"}
    assert drive_sigs <= {"frustration", "lc"}, f"--drive-signal: none, frustration, lc or both, not {a.drive_signal}"
    assert "lc" not in drive_sigs or "progress" in drives_set, "--drive-signal lc needs --reward ...,progress"
    assert "frustration" not in drive_sigs or (a.critic and a.critic_kind == "scalar"), \
        "--drive-signal frustration needs the scalar --critic"
    assert a.progress_gamma is None or ("progress" in drives_set and a.critic and a.critic_kind == "scalar"), \
        "--progress-gamma needs --reward ...,progress and the scalar --critic"
    assert not a.wake_from_prediction or (a.per_turn and a.tether != "none"), \
        "--wake-from-prediction needs --per-turn and a tether (its prediction error)"
    assert a.energy_rates is None or (cal is not None and a.rate_floor is not None and a.rate_ceiling is not None), \
        "--energy-rates: with --energy-calibration, --rate-floor and --rate-ceiling"
    if cal is not None:
        assert a.energy_io, "--energy-calibration covers the input sites: use it with --energy-io"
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
    n_mlp = len(mlp_means)  # sites 0 .. n_mlp - 1 are the MLP outputs
    meter = StepMeter(energy_site_producers(model, lora, len(energy.sites)), lora, trust=a.step_trust or None)
    energy.wake_gradient = a.energy_wake
    site_w = None  # per-site weights for the setpoint-distance reward
    if "energy" in drives_set:  # sites: MLP outputs per layer, then attention outputs per layer, then the input sites
        nl = len(mlp_means)
        if a.energy_reward == "setpoint":
            energy.trace_mode = "setpoint"
            site_w = setpoint_site_weights(nl, a.setpoint_weights)
            energy.trace_sites = set(site_w)
        elif a.reward_sites == "input":
            assert a.energy_io, "--reward-sites input needs --energy-io (energy on the input neurons)"
            energy.trace_sites = {2 * nl, 2 * nl + 1}
        else:
            energy.trace_sites = set(range(a.reward_layers)) | {nl + j for j in range(a.reward_layers)}
    adv_mean, adv_var, step, t_start = 0.0, 1.0, 0, time.time()
    last_ckpt = t_start
    last_probe = 0.0
    publisher = None
    if a.lora_sync:
        from sili_quartz.rl.lora_sync import LoraPublisher, lora_sync_dir

        assert band is None, "--lora-sync sends adapters; --renorm's row moves are not adapters"
        publisher = LoraPublisher(lora, direct, lora_sync_dir(run.name))
        publisher.publish()  # epoch 0, the starting adapters
    returner = None
    if a.weight_return:
        from sili_quartz.rl.lora_sync import WeightReturn

        assert publisher is not None, "--weight-return needs --lora-sync"
        returner = WeightReturn(lora, publisher, lora_sync_dir(run.name))
    assert not (a.online and a.stream_state), "--online takes the newest window; --stream-state picks saved states"
    last_end = None  # --online: the newest decision of the last trained window

    def apply_update(loss, loss_t) -> tuple[float, float | None]:
        """The backward(s) and optimizer step(s): the policy loss through opt; the tether loss (--lr-tether) as
        its own gradient at the same weights, through opt_t or the policy optimizer's second moment."""
        opt.zero_grad(set_to_none=True)
        meter.before_update()
        grad_norm_t = None
        if loss_t is not None:
            # both gradients at the current weights, then each optimizer steps on its own
            shared = tether_params
            energy.inject = False  # energy's gradients go in once, with the policy's backward below
            try:
                g_t = torch.autograd.grad(loss_t, shared, retain_graph=loss.requires_grad, allow_unused=True)
            finally:
                energy.inject = True
            if loss.requires_grad:
                loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], a.clip)) if loss.requires_grad else 0.0
            if loss.requires_grad:
                opt.step()
            for p in shared:
                p.grad = None
            for p, g in zip(shared, g_t):
                p.grad = g
            grad_norm_t = float(torch.nn.utils.clip_grad_norm_(shared, a.clip))
            if opt_t is not None:
                opt_t.step()
                opt_t.zero_grad(set_to_none=True)
            else:  # shared preconditioning: the policy optimizer's second moment, no new state
                with torch.no_grad():
                    beta2 = opt.param_groups[0]["betas"][1]
                    for p in shared:
                        if p.grad is None:
                            continue
                        st = opt.state.get(p, {})
                        v = st.get("exp_avg_sq")
                        # never below the tether gradient's own size: where the policy's second moment is
                        # ~0 (no policy gradient yet, e.g. warm-up) the step would explode; this caps each
                        # element's step at lr (a sign step), and real policy statistics set the scale
                        if v is None:
                            denom = p.grad.abs() + 1e-8
                        else:
                            denom = torch.maximum((v / (1 - beta2 ** float(st["step"]))).sqrt(), p.grad.abs()) + 1e-8
                        p.add_(p.grad / denom, alpha=-tether_lr[id(p)])
                        p.grad = None
        elif loss.requires_grad:
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for g in opt.param_groups for p in g["params"]], a.clip))
            opt.step()
        else:
            grad_norm = 0.0
        return grad_norm, grad_norm_t

    def finish_step() -> tuple[str | None, dict, int]:
        """After a step: weight return, publish (and merge every --merge-every steps), checkpoint."""
        nonlocal last_ckpt
        renormed = 0
        synced = None
        ret = returner.apply() if returner is not None else {}  # between steps: the base = the actor's weights
        if publisher is not None:  # warm-up too: a merge needs its epoch's final adapters published
            # every step: the adapters as they are now (before a merge: also that epoch's final adapters)
            publisher.publish(final=step % a.merge_every == 0)
            synced = f"lora_{publisher.seq}"
        if step % a.merge_every == 0:
            changed = lora.merge()
            reset_adam_state(opt, list(lora.parameters()))
            if opt_t is not None:
                reset_adam_state(opt_t, list(lora.parameters()))
            renormed = 0
            if band is not None:
                moved, renormed = band.step()
                changed = sorted(set(changed) | set(moved))
            if publisher is not None:
                publisher.publish()  # the new epoch: B = 0, A redrawn
                synced = f"lora_{publisher.seq}"
            else:
                path = sync.write(changed + list(direct), meta={"step": step})
                synced = path.name if path else None
            actor_dose = dose_now() if a.actor_dose is None else a.actor_dose
            write_atomic(run / "dose.json", json.dumps({"dose": actor_dose, "step": step}))
        if time.time() - last_ckpt > a.checkpoint_every:
            last_ckpt = time.time()
            ck = run / "checkpoints"
            ck.mkdir(exist_ok=True)
            torch.save({n: t.detach().cpu().half() for n, t in synced_tensors.items()}, ck / f"step_{step:06d}.pt")  # cast on the CPU, not the P40
        return synced, ret, renormed

    def probe() -> None:
        """What the model being trained thinks on the newest frame (evaluation only;
        RUN/probes.jsonl). No history: with past turns the model copies their empty
        thinking blocks and almost never thinks."""
        rows_ = read_rows(run / "actor.jsonl", replay)[-6:]
        if len(rows_) < 6:
            return
        hist = [(Image.open(replay / f"{r['n']:06d}.jpg").convert("RGB"), assistant_content(r)) for r in rows_[:-1]]
        frame = Image.open(replay / f"{rows_[-1]['n']:06d}.jpg").convert("RGB")
        d0 = dose_now()
        energy.enabled = d0 > 0
        energy.set_dose(cost_scale=d0, noise_scale=d0)
        for k in range(a.probe_samples):
            res = reasoning_probe(model, proc, system, frame)
            with open(run / "probes.jsonl", "a") as fh:
                fh.write(json.dumps({"t": round(time.time(), 1), "step": step, "decision": rows_[-1]["n"],
                                     "sample": k, "dose": d0, **res}) + "\n")
    def run_per_turn() -> None:
        """--per-turn: the online learner. One turn per step, from the learner's own carried stream state.
        Each step runs turn t+1's forward with the graph: detached, its frame is the target of turn t's
        prediction, its energy gives t's reward and its state the critic's next value; then turn t's
        backward and one optimizer step. Turn t+1's graph is held and becomes the next step's turn t, so
        each turn is forwarded once. Its saved tensors go through saved-tensor hooks (held_graph), which
        skip autograd's version check: the optimizer step, weight return and the step meter's trust
        scaling change the weights in place while it is held, so its gradient is one update stale (the
        activations from the weights before the update, the backward through the weights after it; the
        difference is one optimizer step). A merge folds the adapters into the base and resets them, so a
        graph held across one is dropped and that turn forwarded again (1 turn in --merge-every); so is a
        graph held across a jump. No window replay; when an actor snapshot newer than the learner's turn
        exists, the learner fell behind and jumps to it.

        --credit-lag K: turn t's action is credited with the reward and critic transition t+K -> t+K+1 (the
        first frames it can change when the actor is pipelined), so turns t+1 .. t+K+1 are forwarded and
        held; a turn's graph is then held K + 1 steps and its gradient K + 1 updates stale."""
        nonlocal step, last_probe
        from sili_quartz.streaming.gamescaling import INTERO_MARK  # noqa: F401  (intero runs unsupported)
        from sili_quartz.streaming.query_slots import merged_grid, pool_cells
        from sili_quartz.streaming.stream_state import continue_snapshot, owed_after

        assert a.reward != "mi" and a.w_rep == 0, \
            "--per-turn: the predictive-information arm is window-only (--no-per-turn)"
        assert critic is None or (a.critic_kind == "scalar" and a.critic_reads == "context"), \
            "--per-turn: only the scalar critic reading the hidden state (--critic-reads context)"
        assert rnd is None and band is None, \
            "--per-turn: --reward rnd and --renorm are window-only (--no-per-turn)"
        assert isinstance(tether, PerTokenTether) or tether is None
        model.gradient_checkpointing_disable()  # one turn's graph fits; energy then runs once per forward
        enc_ = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
        think_ids_ = {"open": enc_(THINK_OPEN), "close": enc_(THINK_CLOSE), "after_end": enc_(THINK_AFTER_END),
                      "end": tok.convert_tokens_to_ids("</think>")}
        frame_of = lambda n: Image.open(replay / f"{n:06d}.jpg").convert("RGB")  # noqa: E731
        snap, base_text, trained, jumps = None, None, 0, 0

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
                if query is not None:
                    s_["slot_src"] = slot_source(img, s_["grid"])
                return s_
            return None

        def turn_input(s_, row):
            text = base_text
            if query is not None:  # the previous frame's slots open the turn, as in the actor's stream
                text = text.replace(USER_TEXT, query.text(s_["grid"]) + USER_TEXT, 1)
                query.prev = s_["slot_src"]
            img = frame_of(row["n"])
            inp, turns_, tids_ = stream_window(model, proc, s_, [row], [img], text, think_ids_, exact_tail=True)
            return inp, turns_[0], tids_, img

        def drive_of(ids_list, turn) -> tuple[float | None, float | None]:
            if not ("energy" in drives_set and energy.trace):
                return None, None
            runs_ = image_runs(ids_list, image_token, [turn["state"]])
            d_ = energy_drive(energy.trace, runs_, site_w)
            g_ = energy_drive(energy.trace_signed, runs_, site_w) if energy.trace_signed else None
            energy.trace, energy.trace_signed = {}, {}
            return (d_[0] if d_ else None), (g_[0] if g_ else None)

        def forward_turn(s_, row, seed: int, hold: bool) -> dict:
            """One turn's forward with the graph from snapshot s_, and what the step needs from it. hold: its
            saved tensors skip autograd's version check, so it survives in-place weight changes until the
            next step's backward (see the docstring)."""
            inp_, turn_, tids_, _ = turn_input(s_, row)
            ids_list_ = inp_["input_ids"][0].tolist()
            th_ = turn_["think"] if row.get("thought") else []
            keep_act_ = [p - 1 for p in turn_["action"]]
            keep_ = torch.tensor(keep_act_ + [p - 1 for p in th_], device=a.device)
            energy.begin_step(seed=seed, at_rest=False)
            with held_graph() if hold else contextlib.nullcontext():
                out_ = model(**inp_, output_hidden_states=True, logits_to_keep=keep_)
            nxt_ = continue_snapshot(inp_["past_key_values"], s_, len(ids_list_), int(inp_["position_ids"].max()) + 1,
                                     owed_after(row, tok), row["n"])
            nxt_["grid"] = inp_["image_grid_thw"][0].tolist()
            if query is not None:
                nxt_["slot_src"] = query.prev
            drive_, gap_ = drive_of(ids_list_, turn_)
            f = {"n": row["n"], "inp": inp_, "turn": turn_, "tids": tids_, "ids_list": ids_list_, "th": th_,
                 "keep_act": keep_act_, "hs": out_.hidden_states, "logits": out_.logits[0], "nxt": nxt_,
                 "drive": drive_, "gap": gap_, "energy_aux": energy.aux_loss(), "energy_kl": energy.kl_loss(),
                 "merges": lora.merges}
            energy.end_step()
            return f

        K = a.credit_lag
        drive_st = {"ema": None}  # --drive-signal frustration: the advantage's 10-step average
        lc_meter = None
        if "lc" in drive_sigs:
            from sili_quartz.energy.controllers import ENGAGEMENT_NEUTRAL, ProgressMeter as _PM, engagement as _eng
            lc_meter = _PM(windows=(10, 100))
        trap_hist: list[float] = []  # --trap-signal: every tether error so far (the run median), the last 13 (window)
        wake = {"ema": None, "w": 1.0}  # --wake-from-prediction: the tether error's running mean, the factor
        surp = {"v": None, "n": 0}  # --reward surprise|noop_dev: per (cell, dim) residual variance of the slots
        if drives_set & {"surprise", "noop_dev"}:
            assert query is not None and a.tether == "tokens", "--reward surprise|noop_dev: the query slots' tether"
        idle_raw = ">0 0 0 ;   ;   ;   ;   ;   ;  " + ACTION_END  # the idle action as the actor samples it
        # sampled stops at " <|" (the end tag's first token); the rest of the tag is owed to the next turn
        idle_ids = tok.encode(idle_raw[:-len("action_end|>")], add_special_tokens=False)

        def slot_column(hs_, ids_, turn_, grid_):
            """The column at the slots opening a turn (its prediction of the turn's frame) and the frame's
            target cells, as PerTokenTether.step_slots takes them for chunk 0; (None, None) without slots."""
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
            """noop_dev: the slots' prediction of rows_[-1]'s frame had rows_[0]'s action been idle. Forwards
            rows_ from snapshot s_ with that action replaced, through the tethered layers only (a hook stops
            the forward), with energy and the step meter off and the slot source restored."""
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
        n_core = 2 * len(mlp_means)  # MLP and attention sites; the input sites come after them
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
                if tether is not None:
                    tether.reset()
            if snap is None or any(snap["n"] + 2 + j not in by_n for j in range(K + 1)):
                if snap is None and len(rows) > 300 and not any(replay.glob("stream_*.pt")):
                    raise SystemExit("--per-turn: 300 decisions and no actor stream snapshot; run the actor "
                                     "with --stream-snapshot-every (or the trainer with --no-per-turn)")
                time.sleep(0.05)
                continue
            want = [by_n[snap["n"] + 1 + j] for j in range(K + 2)]  # turns t .. t+K+1
            row_t, row_n = want[0], want[1]
            assert not row_t.get("intero_text"), "--per-turn: interoception runs are unsupported"
            if not all(r_.get("sampled") for r_ in want):
                snap, held_q = None, []  # a turn without logged tokens: the stream cannot be followed; wait for a snapshot
                continue
            if base_text is None:
                base_text = turn_text(proc, system, USER_TEXT,
                                      PREFILL_REASONING if row_t.get("think_text") else PREFILL_DIRECT)
            d = dose_now()
            energy.enabled = d > 0
            if a.wake_from_prediction:
                for site_ in energy.sites[:n_core]:
                    site_.wake = wake["w"]
            energy.set_dose(cost_scale=d, noise_scale=d)
            # turn t: the forward held from the last step, unless a merge or jump came between
            valid = lambda f_, r_: f_["n"] == r_["n"] and f_["merges"] == lora.merges  # noqa: E731
            cur = held_q[0] if held_q and valid(held_q[0], row_t) else None
            if cur is None:
                held_q = []  # free stale graphs before the new forwards
                cur = forward_turn(snap, row_t, a.seed * 1_000_003 + step, hold=False)
                refwd += 1
            # turns t+1 .. t+K+1, graphs held for the steps that train them; detached, t+1 gives turn t's
            # tether target and t+K -> t+K+1 its reward
            meter.begin_step()  # the step meter samples the newly forwarded turn's tokens
            fut, prev_f = [], cur
            for j in range(1, K + 2):
                f_ = held_q[j] if j < len(held_q) and valid(held_q[j], want[j]) else None
                if f_ is None:
                    f_ = forward_turn(prev_f["nxt"], want[j], a.seed * 1_000_003 + step + j, hold=True)
                fut.append(f_)
                prev_f = f_
            held_q = []
            nf = fut[0]
            rw_a, rw_b = (cur if K == 0 else fut[K - 1]), fut[K]  # the transition credited to turn t's action
            inp, turn, tids, ids_list, th, keep_act = (cur[k] for k in ("inp", "turn", "tids", "ids_list", "th", "keep_act"))
            hs, logits, nxt, gap_t = cur["hs"], cur["logits"], cur["nxt"], cur["gap"]
            drive_t, drive_n = rw_a["drive"], rw_b["drive"]
            energy_aux, energy_kl = cur["energy_aux"], cur["energy_kl"]
            grid_t = inp["image_grid_thw"][0].tolist()
            inp_n, turn_n = nf["inp"], nf["turn"]
            hs_n = tuple(h.detach() for h in nf["hs"])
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
            if drives_set & {"surprise", "noop_dev"}:  # the slots' error on the credited frame t+K+1
                with torch.no_grad():
                    P_b, T_b = slot_column(hs_b, ids_b, turn_b, grid_b)
                if P_b is not None:
                    res_ = (T_b - P_b).pow(2)
                    if surp["v"] is None or surp["v"].shape != res_.shape:
                        surp["v"], surp["n"] = res_.clone(), 0
                    v_ = surp["v"].clamp(min=1e-6)  # the variance before this turn
                    # no reward until v has seen 20 turns: the first ratios run to 1e6 and would set RewardMix's
                    # (never forgotten) scale for the whole run
                    if "surprise" in drives_set and surp["n"] >= 20:
                        per_drive["surprise"] = {0: float(0.5 * (res_ / v_).sum())}
                    if "noop_dev" in drives_set and surp["n"] >= 20:
                        t_i = time.time()
                        P_0 = idle_column(want[:K + 2], snap)
                        surp_s = round(time.time() - t_i, 3)
                        if P_0 is not None and P_0.shape == T_b.shape:
                            v_d = torch.maximum(v_, v_.mean()) if a.noop_dev_floor == "mean" else v_
                            per_drive["noop_dev"] = {0: float(0.5 * ((T_b - P_0).pow(2) / v_d).sum())}
                    surp["n"] += 1
                    alpha_s = max(1.0 / surp["n"], 0.01)
                    surp["v"] = (1 - alpha_s) * surp["v"] + alpha_s * res_
            sp_err = None
            if selfpred is not None:  # learning progress of the self-predictor, on the credited transition
                sp_err = selfpred.step(hs_a, turn_a["state"], hs_b, turn_b["state"])
                progress_meter.update(sp_err)
                per_drive["progress"] = {0: progress_meter.progress(progress_meter.windows[0])}
            progress_r = per_drive.pop("progress", None) if "progress" in getattr(critic, "heads", ()) else None
            effect_r = per_drive.pop("noop_dev", None) if "effect" in getattr(critic, "heads", ()) else None
            if effect_r:  # standardized by its own running statistics, as RewardMix does for each drive: raw
                # values run to ~4e4 and would set the critic's loss, and through the shared gradient clip
                # shrink every other gradient (EFX_head, 1098f5b: frustration never fired)
                effect_raw = effect_r
                effect_r = mix.standardize("noop_dev", effect_r)
            rewards = mix(per_drive) if per_drive and all(per_drive.values()) else {}
            # the prediction of turn t's next frame
            tres = None
            if tether is not None:
                img_run = image_runs(ids_list, image_token, [turn["state"]])[0]
                img_idx = torch.arange(*img_run, device=a.device)
                if query is not None:  # the slots opening turn t predict turn t's frame: one turn
                    slot_run = [r_ for r_ in query.slot_runs(ids_list) if r_[1] <= img_run[0]]
                    slot_idx = torch.arange(*slot_run[-1], device=a.device) if slot_run else img_idx[:0]
                    tres = tether.step_slots(hs, slot_idx, img_idx, grid_t, pool=query.k)
                else:  # frame t's patches predict frame t+1's input: t with the graph, t+1 as the target
                    run_n = image_runs(inp_n["input_ids"][0].tolist(), image_token, [turn_n["state"]])[0]
                    tether.reset()
                    tether.step(hs, img_idx)
                    tres = tether.step(hs_n, torch.arange(*run_n, device=a.device))
            # the critic: one transition
            loss_critic, adv, critic_info = None, {}, {}
            c_t = hs_a[-1][0, turn_a["state"]].float()
            c_n = hs_b[-1][0, turn_b["state"]].float()
            if critic is not None and rewards:
                heads_r = {"energy": rewards[0]}
                if a.critic_pred and tres is not None:
                    heads_r["pred"] = tres["pair_skill"]
                if progress_r is not None:  # its own head and discount (--progress-gamma)
                    heads_r["progress"] = progress_r[0]
                if effect_r is not None:  # its own head (--critic-effect)
                    heads_r["effect"] = effect_r[0]
                loss_critic, adv0, critic_info = critic.step_one(c_t, heads_r, c_n)
                adv = {0: adv0} if adv0 is not None else {}
            elif rewards:
                adv_mean_var[0] = 0.99 * adv_mean_var[0] + 0.01 * rewards[0]
                adv_mean_var[1] = 0.99 * adv_mean_var[1] + 0.01 * (rewards[0] - adv_mean_var[0]) ** 2
                adv = {0: max(-3.0, min(3.0, (rewards[0] - adv_mean_var[0]) / (adv_mean_var[1] ** 0.5 + 1e-6)))}
            # PPO on turn t's sampled tokens
            n_act = len(keep_act)
            act_logits = (output_energy(energy, logits[:n_act, vocab].float(), cols_t) if cols
                          else logits[:n_act, vocab].float())
            pos = torch.tensor(turn["action"], device=a.device)
            tgt = vocab_index[tids[pos]]
            ok = tgt >= 0
            allowed = turn_mask(grammar, tgt.tolist()).to(a.device) if grammar is not None else None
            lp_all, plp = masked_log_probs(act_logits, allowed)
            if allowed is not None:
                lp_all = lp_all.clamp(min=-30.0)
            lp_tok = torch.where(ok, lp_all.gather(1, tgt.clamp(min=0)[:, None])[:, 0],
                                 torch.zeros_like(tgt, dtype=torch.float))
            ent = -plp.sum(-1)[ok].mean()
            loss_pg = torch.zeros((), device=a.device)
            matched = think_matched = 0
            sampled, old = row_t.get("sampled"), row_t.get("sampled_logp")
            if 0 in adv and tids[pos].tolist() == sampled:
                matched = 1
                new_lp, old_lp = lp_tok, torch.tensor(old, device=a.device)
                if th and len(row_t.get("thought_logp") or []) == len(th):
                    think_matched = 1
                    lp_th = logits[n_act:][:, think_vocab].float().log_softmax(-1)
                    new_lp = torch.cat([lp_th.gather(1, think_index[tids[torch.tensor(th, device=a.device)]][:, None])[:, 0],
                                        new_lp])
                    old_lp = torch.cat([torch.tensor(row_t["thought_logp"], device=a.device), old_lp])
                ratio = torch.exp(new_lp - old_lp)
                loss_pg = -torch.min(ratio * adv[0], ratio.clamp(1 - a.ppo_eps, 1 + a.ppo_eps) * adv[0]).mean()
            # health
            pr = participation_ratio(hs[CENTRE][0])
            lam = dual.lam
            loss_h = (lam * torch.relu(dual.floor - pr) / dual.floor) if dual.floor else torch.zeros((), device=a.device)
            share = None
            if dual_in.enabled:
                share = input_share(hs, a.tether_chunk).mean()
                if dual_in.floor:
                    loss_h = loss_h + dual_in.penalty(share)
            loss = a.w_pg * loss_pg + a.w_health * loss_h
            if loss_critic is not None:
                loss = loss + loss_critic
            if energy_aux is not None or energy_kl is not None:
                loss = loss + 0.0 * hs[-1].float().mean()  # the backward reaches every energy site
            loss_t = None
            if tres is not None:
                if a.lr_tether is None:
                    loss = loss + a.w_tether * tres["tether_loss"]
                else:
                    loss_t = a.w_tether * tres["tether_loss"]
            grad_norm, grad_norm_t = apply_update(loss, loss_t)
            shares = energy.setpoint_shares() if energy_aux is not None else {}
            dzs = meter.after_update()
            wake_used = wake["w"]
            drive_out = None
            if "frustration" in drive_sigs and 0 in adv:
                x_ = float(adv[0])
                drive_st["ema"] = x_ if drive_st["ema"] is None else 0.9 * drive_st["ema"] + 0.1 * x_
                beta_ = float(critic_info.get("energy", {}).get("beta", 0.0))
                drive_out = {"frustrated": bool(beta_ > 0.5 and drive_st["ema"] < -0.69),
                             "ema": round(drive_st["ema"], 4), "beta": round(beta_, 4)}
            if lc_meter is not None and sp_err is not None:
                lc_meter.update(sp_err)
                if lc_meter.ready(100):
                    u_long = lc_meter.utility(100)
                    eng_ = _eng(lc_meter.utility(10) - u_long * (10 / 100) ** 1.5, u_long)
                    drive_out = {**(drive_out or {}),
                                 "lc_scale": round(min(1.0, max(0.0, (ENGAGEMENT_NEUTRAL - eng_) / ENGAGEMENT_NEUTRAL)), 4),
                                 "engagement": round(eng_, 4)}
            if drive_out is not None:
                drive_out["t"] = round(time.time(), 2)
                tmp_d = run / "drive.json.tmp"
                tmp_d.write_text(json.dumps(drive_out))
                os.replace(tmp_d, run / "drive.json")
            if a.trap_signal and tres is not None and tres.get("tether_mse") is not None:
                trap_hist.append(float(tres["tether_mse"]))
                if len(trap_hist) >= 13:
                    win_ = sum(trap_hist[-13:]) / 13
                    med_ = float(statistics.median(trap_hist))
                    tmp_ = run / "trap.json.tmp"
                    tmp_.write_text(json.dumps({"surprised": bool(win_ > 3.5 * med_), "window": round(win_, 4),
                                                "median": round(med_, 4), "t": round(time.time(), 2)}))
                    os.replace(tmp_, run / "trap.json")
            if a.wake_from_prediction and tres is not None and tres.get("tether_mse") is not None:
                err_ = float(tres["tether_mse"])  # this turn's input prediction error sets the next turn's arousal
                if wake["ema"] is not None and wake["ema"] > 0:
                    wake["w"] = min(2.0, max(0.5, err_ / wake["ema"]))
                alpha_ = 1.0 - a.critic_gamma
                wake["ema"] = err_ if wake["ema"] is None else (1 - alpha_) * wake["ema"] + alpha_ * err_
            del hs, hs_n, hs_a, hs_b, logits, loss, loss_t
            held_q, nf, fut = fut, None, None  # one reference: a jump or merge then frees them before re-forwarding
            step += 1
            trained += 1
            dual.update(float(pr))
            if share is not None:
                share_now[0] = float(share)
                dual_in.update(float(share))
            synced, ret, _ = finish_step()
            snap = nxt
            row = {"t": round(time.time(), 3), "step": step, "per_turn": True, "turn": row_t["n"],
                   "newest_decision": rows[-1]["n"], "behind": rows[-1]["n"] - want[-1]["n"], "jumps": jumps,
                   "credit_lag": K, "reward_turns": [n_a, n_b],
                   **({"wake": round(wake_used, 3)} if a.wake_from_prediction else {}),
                   **({"selfpred_err": round(sp_err, 5)} if sp_err is not None else {}),
                   **({"idle_fwd_s": surp_s} if surp_s is not None else {}),
                   **({"drive_signal": drive_out} if drive_out is not None else {}),
                   "reforwarded": refwd,
                   "reward_mean": round(rewards[0], 4) if rewards else None,
                   **({f"reward_{k}": round(v[0], 4) for k, v in per_drive.items() if v}),
                   **({"reward_progress": round(progress_r[0], 5)} if progress_r else {}),
                   **({"reward_noop_dev": round(effect_raw[0], 4), "reward_effect_std": round(effect_r[0], 4)}
                      if effect_r else {}),
                   "logp_mean": round(float(lp_tok[ok].mean()), 3), "loss_pg": round(float(loss_pg), 4),
                   "ppo_turns": matched, "think_turns": think_matched, "pr": round(float(pr), 3),
                   "floor": dual.floor, "lam": round(lam, 4), "ent": round(float(ent), 4), "dose": round(d, 4),
                   "energy_changed": energy.changed_count() if d > 0 else 0,
                   "energy_intervened": energy.intervened_count() if d > 0 else 0,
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
                row["query_pool"] = query.k if query is not None else 0
            if share is not None:
                row["share"] = round(float(share), 4)
            with open(log_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            if step <= 3 or step % 50 == 0:
                print(json.dumps(row), flush=True)

    print(json.dumps({"arm": a.arm, "dose": a.dose, "lora_params": sum(p.numel() for p in lora.parameters()),
                      "direct_params": sum(p.numel() for p in direct.values())}), flush=True)

    adv_mean_var = [0.0, 1.0]  # --per-turn without a critic: the reward's running mean and variance
    if a.per_turn:
        run_per_turn()
    while not a.per_turn and (not a.seconds or time.time() - t_start < a.seconds) and (not a.steps or step < a.steps):
        if a.probe_every and time.time() - last_probe > a.probe_every:
            last_probe = time.time()
            probe()
        t0 = time.time()
        rows = read_rows(run / "actor.jsonl", replay)
        recent = rows[-a.recent:]
        if a.stream_state:
            # a window right after a saved state, all of its decisions logged, in order
            at = {r["n"]: i for i, r in enumerate(recent)}
            snaps = [q for q in replay.glob("stream_*.pt")
                     if all(int(q.stem.split("_")[1]) + j in at for j in range(1, a.window + 1))]
            if not snaps:
                time.sleep(2)
                continue
            snap_path = random.choice(snaps)
            try:
                snap = torch.load(snap_path, map_location="cpu", weights_only=True)
            except (OSError, RuntimeError, EOFError):
                continue  # dropped from the ring meanwhile
            i0 = at[snap["n"] + 1]
            win = recent[i0:i0 + a.window]
            if any(not r.get("sampled") for r in win):
                continue
            if stream_text is None:
                stream_text = turn_text(proc, system, USER_TEXT,
                                        PREFILL_REASONING if win[0].get("think_text") else PREFILL_DIRECT)
            frames_ = [Image.open(replay / f"{r['n']:06d}.jpg").convert("RGB") for r in win]
            inp, turns, tids = stream_window(model, proc, snap, win, frames_, stream_text, think_ids)
            del snap
            ids = inp["input_ids"][0]
        else:
            if a.online:
                # the newest window, once there is a decision it has not trained on
                if len(recent) < a.window or recent[-1]["n"] == last_end:
                    time.sleep(0.1)
                    continue
                win = recent[-a.window:]
                last_end = win[-1]["n"]
            else:
                end = random.randrange(a.window, len(recent) + 1)
                win = recent[end - a.window:end]
            inp = window_inputs(win)
            ids = inp["input_ids"][0]
            tids = ids  # the targets: the tokens at each position (the stream window overrides the held-back ones)
            turns = turn_positions(ids.tolist(), tok, prefill="<|action_start|")
        if len(turns) < 3:
            continue
        d = dose_now()
        energy.enabled = d > 0
        energy.set_dose(cost_scale=d, noise_scale=d)
        # start from the actor's energy state at (or just before) the window, not from rest:
        # the actor never resets its energy during a session
        snap = None
        if d > 0:
            snaps = sorted(replay.glob("energy_*.pt"))
            older = [q for q in snaps if int(q.stem.split("_")[1]) <= win[0]["n"]]
            snap = older[-1] if older else None
        if snap is not None:
            try:
                energy.load_states(torch.load(snap, map_location="cpu", weights_only=True), a.device)
            except (OSError, RuntimeError, EOFError):
                snap = None  # a file still being written
        energy.begin_step(seed=a.seed * 1_000_003 + step, at_rest=snap is None)
        meter.begin_step()
        warm = not pi.ready()  # fill the pair bank first, forward only
        # logits only where an action token is predicted (the head is 248k wide)
        keep_act = [p - 1 for t in turns for p in t["action"]]
        # short thoughts: their positions too, so the thought tokens are trained with the action
        th_pos = {k: (t["think"] or None) if "think" in t else thought_positions(ids.tolist(), t, win[k].get("thought") or [])
                  for k, t in enumerate(turns) if win[k].get("thought")}
        think_missed = sum(v is None for v in th_pos.values())
        th_pos = {k: v for k, v in th_pos.items() if v is not None}
        keep_th = [p - 1 for v in th_pos.values() for p in v]
        keep = torch.tensor(keep_act + keep_th, device=a.device)
        row_of = {int(p): i for i, p in enumerate(keep.tolist())}
        with torch.set_grad_enabled(not warm):
            out = model(**inp, output_hidden_states=True, logits_to_keep=keep)
        hs = out.hidden_states
        st = torch.tensor([t["state"] for t in turns], device=a.device)
        feats = {"s": hs[CENTRE][0, st],
                 "a": torch.stack([hs[CENTRE][0, t["action"]].mean(0) for t in turns]),
                 "rA": hs[REGION_A][0, st], "rB": hs[REGION_B][0, st]}
        with torch.set_grad_enabled(not warm):
            res = pi(feats)
            tres = None
            if isinstance(tether, PerTokenTether):
                if query is not None:
                    tres = tether(hs, image_runs(ids.tolist(), image_token, [t["state"] for t in turns]),
                                  slots=query.slot_runs(ids.tolist()), grids=inp["image_grid_thw"].tolist(),
                                  pool=query.k)
                else:
                    tres = tether(hs, image_runs(ids.tolist(), image_token, [t["state"] for t in turns]))
        # log pi of each turn's sampled action tokens, over the restricted vocabulary
        logits = out.logits[0]
        del out
        lps, tok_lp, ents = [], [], []
        # one sequence over all action positions, so the output energy steps through them in order
        n_act = len(keep_act)  # action rows first; the thought rows after them see no output energy
        act_logits = (output_energy(energy, logits[:n_act, vocab].float(), cols_t) if cols
                      else logits[:n_act, vocab].float())
        th_lp = {}  # turn -> log pi of each sampled thought token, over the thought vocabulary (T = 1)
        for k, v in th_pos.items():
            r_ = torch.tensor([row_of[q - 1] for q in v], device=a.device)
            lp_th = logits[r_][:, think_vocab].float().log_softmax(-1)
            th_lp[k] = lp_th.gather(1, think_index[tids[torch.tensor(v, device=a.device)]][:, None])[:, 0]
        for t in turns:
            pos = torch.tensor(t["action"], device=a.device)
            tgt = vocab_index[tids[pos]]
            ok = tgt >= 0
            rows_ = torch.tensor([row_of[int(p) - 1] for p in t["action"]], device=a.device)
            allowed = turn_mask(grammar, tgt.tolist()).to(a.device) if grammar is not None else None
            lp_all, plp = masked_log_probs(act_logits[rows_], allowed)
            if allowed is not None:
                lp_all = lp_all.clamp(min=-30.0)  # a target outside the mask (never sampled so) stays finite
            lp_tok = torch.where(ok, lp_all.gather(1, tgt.clamp(min=0)[:, None])[:, 0], torch.zeros_like(tgt, dtype=torch.float))
            lps.append(lp_tok[ok].mean())
            ents.append(-plp.sum(-1)[ok].mean())
            tok_lp.append(lp_tok)
        lps = torch.stack(lps)
        # rewards by turn index: the arm's pointwise MI for every turn but the last, or the
        # empowerment of the window's last state for the action that led to it
        drives = None
        loss_nov = None
        groups_t = None  # per-turn energy reading (8 layer groups) for the vector critic
        read_t = None  # per-turn 8-group energy reading as the critic's input (--critic-reads energy)
        energy_gap = None  # signed mean(energy - setpoint) over the window's frames: > 0 underactive, < 0 overactive
        if "energy" in drives_set and energy.trace:
            frame_runs = image_runs(ids.tolist(), image_token, [t["state"] for t in turns])
            drives = energy_drive(energy.trace, frame_runs, site_w)
            if energy.trace_signed:
                gaps = energy_drive(energy.trace_signed, frame_runs, site_w)
                energy_gap = sum(gaps) / len(gaps) if gaps else None
            def group_reading(G: int) -> torch.Tensor:
                per_g = n_layers // G
                return torch.tensor([[float(sum(energy.trace[i][t["state"]]
                                                for l in range(g * per_g, (g + 1) * per_g)
                                                for i in (l, n_layers + l)) / (2 * per_g))
                                      for g in range(G)] for t in turns], device=a.device)

            if critic is not None and a.critic_reads == "energy":
                read_t = group_reading(8)
            if critic is not None and a.critic_kind == "vector":
                # each turn's energy reading at the user turn's end, at --critic-groups resolution:
                # 48 = every site (MLP l, then attention n_layers + l); else groups of layers, both sites averaged
                if a.critic_groups == 2 * n_layers:
                    groups_t = torch.tensor([[float(energy.trace[i][t["state"]]) for i in range(2 * n_layers)]
                                             for t in turns], device=a.device)
                else:
                    groups_t = group_reading(a.critic_groups)
            energy.trace = {}
            energy.trace_signed = {}
        per_drive: dict[str, dict[int, float]] = {}
        rewards = {}
        if a.reward == "mi":
            rewards = {k: float(v) for k, v in enumerate(res["reward"])} if res["mi"] is not None else {}
        if "energy" in drives_set:
            rewards = {}
            if drives and not warm:
                # the trainer's energy starts at rest each window, so the drive builds up with the frame's
                # position; subtract each position's running mean drive reduction so only what happened counts.
                # --credit-lag K: turn k's action is credited with frames k+K -> k+K+1
                K = a.credit_lag
                for k in range(len(turns) - 1 - K):
                    diff = drives[k + K] - drives[k + K + 1]
                    n_k, s_k = drive_base.get(k + K, (0, 0.0))
                    rewards[k] = diff - (s_k / n_k if n_k else diff)
                    drive_base[k + K] = (n_k + 1, s_k + diff)
            per_drive["energy"] = rewards
        if drives_set & {"episodic", "rnd"}:
            if len(turns) == len(win):
                runs_ = image_runs(ids.tolist(), image_token, [t["state"] for t in turns])
                reps = torch.stack([hs[a.novelty_layer][0, s0:s1].mean(0) for s0, s1 in runs_]).detach().float()
                if episodic is not None:
                    nov = episodic(reps, [r["n"] for r in win])
                    per_drive["episodic"] = ({k: nov[k + 1 + a.credit_lag] for k in range(len(turns) - 1 - a.credit_lag)}
                                             if not warm else {})
                if rnd is not None:
                    nov_r, loss_nov = rnd(reps)
                    per_drive["rnd"] = ({k: nov_r[k + 1 + a.credit_lag] for k in range(len(turns) - 1 - a.credit_lag)}
                                        if not warm else {})
        if per_drive:
            rewards = mix(per_drive) if all(per_drive.values()) else {}
        loss_critic = None
        # the critic's input: the state at the user turn's end (detached), plus the energy reading with
        # --critic-reads energy
        c_in = None
        if critic is not None:
            c_in = hs[-1][0, st].detach().float()
            if a.critic_reads == "energy":
                c_in = torch.cat([c_in, read_t], -1) if read_t is not None else None
        adv_critic = None  # the WarmCritic's summed advantage per turn (replaces the plain normalization)
        critic_info = {}
        if critic is not None and c_in is not None and rewards and len(turns) == len(win) and a.critic_kind == "scalar":
            # value of each turn's state (the user turn's end, after the frame and energy reading); heads:
            # energy (the reward above) and, with --critic-pred, the predictor's skill on the transition
            heads_r = {"energy": rewards}
            if a.critic_pred and tres is not None and not warm:
                heads_r["pred"] = {k: v for k, v in tres["pair_skill"].items() if k in rewards}
            loss_critic, adv_critic, critic_info = critic.step(c_in, heads_r)
        elif critic is not None and c_in is not None and rewards and len(turns) == len(win) and groups_t is not None:
            # the whole future energy reading per layer group (lower = better), TD per group
            v = critic(c_in)  # (turns, G)
            # middle-weighted, per group (48: each site takes its layer's weight)
            G = a.critic_groups
            lw = setpoint_site_weights(n_layers if G == 2 * n_layers else G, "middle")
            gw = torch.tensor([lw[g] for g in range(G)], device=a.device)
            td = {k: groups_t[k + 1] + a.critic_gamma * v[k + 1].detach() - v[k] for k in rewards}
            loss_critic = torch.stack([x.pow(2).mean() for x in td.values()]).mean()
            # advantage: the distances came out lower than expected = good
            rewards = {k: float(-(x.detach() * gw).sum() / gw.sum()) for k, x in td.items()}
        r_mean = sum(rewards.values()) / len(rewards) if rewards else 0.0
        matched = think_matched = 0
        loss_rep = -res["mi"] if res["mi"] is not None else torch.zeros((), device=a.device)
        loss_pg = torch.zeros((), device=a.device)
        if rewards:
            adv_mean = 0.99 * adv_mean + 0.01 * r_mean
            adv_var = 0.99 * adv_var + 0.01 * sum((v - adv_mean) ** 2 for v in rewards.values()) / len(rewards)
            adv = {k: max(-3.0, min(3.0, (v - adv_mean) / (adv_var ** 0.5 + 1e-6))) for k, v in rewards.items()}
            if adv_critic:
                adv = adv_critic
            # PPO: per-token ratio against the log-prob the actor sampled with, on the
            # tokens it actually sampled (the end tag after '<' is filled in, not sampled)
            per_turn = []  # (per-token PPO loss, new log-probs, old log-probs, advantage) per matched turn
            for k, t in enumerate(turns[:-1]):
                if k not in adv:
                    continue
                sampled, old = win[k].get("sampled"), win[k].get("sampled_logp")
                if not sampled or tids[t["action"][:len(sampled)]].tolist() != sampled:
                    continue
                matched += 1
                new_lp = tok_lp[k][:len(sampled)]
                old_lp = torch.tensor(old, device=a.device)
                if k in th_lp and len(win[k].get("thought_logp") or []) == len(th_lp[k]):
                    think_matched += 1
                    new_lp = torch.cat([th_lp[k], new_lp])
                    old_lp = torch.cat([torch.tensor(win[k]["thought_logp"], device=a.device), old_lp])
                ratio = torch.exp(new_lp - old_lp)
                pg = -torch.min(ratio * adv[k], ratio.clamp(1 - a.ppo_eps, 1 + a.ppo_eps) * adv[k])
                per_turn.append((pg, new_lp, old_lp, torch.full_like(new_lp, adv[k])))
            terms = [x[0].mean() for x in per_turn]
            loss_pg = torch.stack(terms).mean() if terms else torch.zeros((), device=a.device)
        pr = participation_ratio(hs[CENTRE][0])
        lam = dual.lam
        floor = dual.floor or float(pr)
        loss_h = (lam * torch.relu(floor - pr) / floor) if dual.floor else torch.zeros((), device=a.device)
        ent = torch.stack(ents).mean()  # entropy of the action tokens, restricted vocabulary (nats)
        share = None
        if dual_in.enabled:
            shares = input_share(hs, a.tether_chunk)
            share = shares.mean()
            if dual_in.floor:
                loss_h = loss_h + dual_in.penalty(share)
        loss = a.w_rep * loss_rep + a.w_pg * loss_pg + a.w_health * loss_h
        if "self_loss" in res:
            loss = loss + res["self_loss"]
        if loss_critic is not None:
            loss = loss + loss_critic
        energy_aux = energy.aux_loss() if not warm else None
        energy_kl = energy.kl_loss() if not warm else None
        if energy_aux is not None or energy_kl is not None:
            # its gradient is added in the backward at each energy site (closed form, no graph kept);
            # a zero-weighted term on the last hidden state makes the backward reach every layer
            loss = loss + 0.0 * hs[-1].float().mean()
        loss_t = None
        if tres is not None and not warm:
            if a.lr_tether is None:
                loss = loss + a.w_tether * tres["tether_loss"]
            else:
                loss_t = a.w_tether * tres["tether_loss"]

        if loss_nov is not None and not warm:
            loss = loss + loss_nov  # trains the RND predictor only (its input is detached)
        grad_norm, grad_norm_t = apply_update(loss, loss_t)
        shares = energy.setpoint_shares() if energy_aux is not None else {}
        dzs = meter.after_update()
        energy.end_step()
        step += 1
        dual.update(float(pr))
        if share is not None:
            share_now[0] = float(share)
            dual_in.update(float(share))
        if bored is not None and res["mi"] is not None:
            bored.update(r_mean)
        synced, ret, renormed = finish_step()
        row = {"t": round(time.time(), 3), "step": step, "warm": warm, "decision_end": win[-1]["n"],
               "newest_decision": rows[-1]["n"], "mi": None if res["mi"] is None else round(float(res["mi"]), 4),
               "reward_mean": round(r_mean, 4), "logp_mean": round(float(lps.mean()), 3),
               "loss_pg": round(float(loss_pg), 4), "ppo_turns": matched, "think_turns": think_matched, "think_missed": think_missed, "pr": round(float(pr), 3), "floor": dual.floor,
               "lam": round(lam, 4), "ent": round(float(ent), 4),
               "energy_snapshot": None if snap is None else int(snap.stem.split("_")[1]),
               "dose": round(d, 4), "energy_changed": energy.changed_count() if d > 0 else 0,
               "energy_intervened": energy.intervened_count() if d > 0 else 0,
               **({"energy_aux": round(float(energy_aux), 3)} if energy_aux is not None else {}),
               **({"energy_kl": round(float(energy_kl), 4)} if energy_kl is not None else {}),
               **({"energy_gap": round(energy_gap, 4)} if energy_gap is not None else {}),
               # the setpoint's share of each energy site's gradient: max over sites, mean over
               # the MLP sites, and the last block's MLP site (the one with no task gradient at --w-pg 0)
               **({"sp_share_max": round(max(shares.values()), 3),
                   "sp_share_mlp": round(sum(shares.get(l, 0.0) for l in range(n_mlp)) / n_mlp, 3),
                   "sp_share_last": round(shares.get(n_mlp - 1, 0.0), 3)} if shares else {}),
               # one step's move of each site's operating point, |dz| / std z (StepMeter; before --step-trust)
               **({"dz_max": round(max(dzs.values()), 4),
                   "dz_mlp": round(sum(dzs.get(l, 0.0) for l in range(n_mlp)) / n_mlp, 4),
                   "dz_last": round(dzs.get(n_mlp - 1, 0.0), 4),
                   "dz_trusted": sum(v > a.step_trust for v in dzs.values()) if a.step_trust else 0,
                   # reading checks (StepMeter docstring): sites sampled below 64 tokens, fewest distinct
                   # sampled tokens, largest share of near-constant neurons left out of a median
                   "dz_undersampled": sum(m["tokens"] < SAMPLE_TOKENS for m in meter.info.values()),
                   "dz_min_distinct": min(m["distinct"] for m in meter.info.values()),
                   "dz_flat_max": round(max(m["flat"] for m in meter.info.values()), 4)} if dzs else {}),
               **({"critic_loss": round(float(loss_critic), 4)} if loss_critic is not None else {}),
               **{f"critic_{h}_{k}": v for h, d in critic_info.items() for k, v in d.items()},
               "grad_norm": round(grad_norm, 3), **({"grad_norm_tether": round(grad_norm_t, 3)} if grad_norm_t is not None else {}),
               "tokens": int(ids.numel()), "seconds": round(time.time() - t0, 2), "synced": synced,
               "gpu_gib": round(torch.cuda.max_memory_allocated(a.device) / 2**30, 2), **ret}
        if tres is not None:
            row["tether_mse"] = round(tres["tether_mse"], 4)
            row["tether_copy_mse"] = round(tres["tether_copy_mse"], 4)
            if "tether_chunk_mse" in tres:
                row["tether_chunk_mse"] = tres["tether_chunk_mse"]
                row["tether_chunk_copy_mse"] = tres["tether_chunk_copy_mse"]
            if "tether_top_mse" in tres:
                row["tether_top_mse"], row["tether_top_copy_mse"] = tres["tether_top_mse"], tres["tether_top_copy_mse"]
            row["query_pool"] = query.k if query is not None else 0
            if "tether_raw_copy_mse" in tres:
                row["tether_raw_copy_mse"] = tres["tether_raw_copy_mse"]
        if drives is not None:
            row["drive"] = [round(x, 4) for x in drives]
        if share is not None:
            row.update({"share": round(float(share), 4), "share_chunks": [round(float(x), 4) for x in shares],
                        "floor_in": dual_in.floor, "ceil_in": dual_in.ceiling, "lam_in": round(dual_in.lam, 4),
                        "lam_in_hi": round(dual_in.lam_hi, 4)})
        if band is not None and step % a.merge_every == 0:
            row["renorm_rows"] = renormed
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if step <= 3 or step % 10 == 0:
            print(json.dumps(row), flush=True)
    if publisher is not None:
        # the learner's effective weights at the end (merged + current adapter), for the actor-drift check
        # (tools/probes/lora_drift.py against the actor's lora_actor_final.pt); fp32 math here, cast on the CPU
        with torch.no_grad():
            eff = {name + ".weight": (lin.weight.float() + lora.scale * lora.B[name.replace(".", "_")].float()
                                      @ lora.A[name.replace(".", "_")].float()).cpu().half()
                   for name, lin in linears.items()}
        torch.save({"seq": publisher.seq, "weights": eff}, run / "lora_learner_final.pt")


if __name__ == "__main__":
    main()
