"""Can the model itself be the energy critic? Compared with a fitted value head (GPU).

    python tools/probes/self_critic_probe.py --ref RUN --windows 200 --out sc.jsonl [CHECKPOINT]

For W-turn windows of a recorded run (frames and the actor's actions, replayed):
1. energy at --dose with the setpoint trace gives, per turn, the 8 layer-group
   setpoint distances at the end of the user turn (the interoception reading) and the
   frame's weighted setpoint distance D (mean over its image tokens, middle layers most,
   as the trainer's --energy-reward setpoint);
2. the window is rendered again with the reading after each frame ("energy ... best
   0.00, worst 3.00", as --intero), plus a critic question after the last one (score 0
   best ... 9 worst: what will the next turns get?). The self-critic score is the expected
   digit under the model's answer distribution;
3. a value head: ridge from the hidden state at the last user turn's end, fitted on the
   first 70 % of windows, scored on the rest.
Both are correlated (Spearman, on the held-out windows) with the last turn's status D_t
and with the return: the mean distance over the next --horizon turns (what a critic
predicts). Lower is better for all three.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))

from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.actor_objective import (  # noqa: E402
    energy_drive, image_runs, make_energy, measure_site_means, setpoint_site_weights, turn_positions,
)
from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt, intero_text  # noqa: E402

# a critic question: the state (frames, actions, energy reading with both ends of the scale) is in the
# context; the answer is the expected future score on a fixed scale (0 best ... 9 worst)
QUESTION = ("Score 0 is best (every neuron at its setpoint) and 9 is worst. "
            "What score will the next turns get? Answer with one digit:")


def spearman(a: list[float], b: list[float]) -> float:
    ra = torch.tensor(a).argsort().argsort().float()
    rb = torch.tensor(b).argsort().argsort().float()
    return float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", default="base")
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--windows", type=int, default=200)
    ap.add_argument("--window", type=int, default=4, help="turns per window (the last one is evaluated; --horizon more give the return)")
    ap.add_argument("--horizon", type=int, default=3, help="turns after the evaluated one whose mean distance is the return")
    ap.add_argument("--dose", type=float, default=33.0)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
    if a.checkpoint != "base":
        load_checkpoint(model, a.checkpoint)
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    rows = read_rows(a.ref / "actor.jsonl", a.ref / "replay")
    span = a.window + a.horizon
    ok = [i for i in range(len(rows) - span) if rows[i + span - 1]["n"] - rows[i]["n"] == span - 1]
    rng = random.Random(a.seed)
    starts = sorted(rng.sample(ok, min(a.windows, len(ok))))
    digits = [tok.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]
    image_token = model.config.image_token_id
    n_layers = len(model.model.language_model.layers)

    def render(win, readings=None, question=False):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for k, r in enumerate(win):
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            extra = [{"type": "text", "text": intero_text(readings[k])}] if readings is not None else []
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}] + extra})
            if question and k == len(win) - 1:
                break
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        if question:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": QUESTION}]})
            return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                            continue_final_message=True).to(a.device)
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    first = render(rows[starts[0]:starts[0] + span])
    mlp_means, attn_means = measure_site_means(model, lambda: model(**first, logits_to_keep=1))
    energy = make_energy(model, mlp_means, attn_means)
    energy.set_dose(cost_scale=a.dose, noise_scale=a.dose)
    energy.trace_mode = "setpoint"
    site_w = setpoint_site_weights(n_layers, "middle")
    energy.trace_sites = set(site_w)
    per = n_layers // 8

    samples = []
    with torch.no_grad():
        for w_i, s0 in enumerate(starts):
            win = rows[s0:s0 + span]
            inp = render(win)
            ids = inp["input_ids"][0].tolist()
            turns = turn_positions(ids, tok, prefill="<|action_start|")
            if len(turns) != span:
                continue
            energy.begin_step(seed=w_i, at_rest=True)
            model(**inp, logits_to_keep=1)
            states = [t["state"] for t in turns]
            d_frame = energy_drive(energy.trace, image_runs(ids, image_token, states), site_w)
            # each turn's reading: the 8 layer groups' setpoint distance at the end of the user turn
            readings = [[float(sum(energy.trace[i][s] for l in range(g * per, (g + 1) * per)
                                   for i in (l, n_layers + l)) / (2 * per)) for g in range(8)] for s in states]
            energy.trace = {}
            energy.end_step()
            # the question after the last evaluated turn (turn window-1); the extra row gives D_t+1
            q = render(win[:a.window], readings[:a.window], question=True)
            out = model(**q, output_hidden_states=True, logits_to_keep=1)
            # the model's expected score: digit probabilities renormalized over 0..9
            pd = out.logits[0, -1].float()[digits].softmax(-1)
            expected = float((pd * torch.arange(10, device=pd.device)).sum())
            q_ids = q["input_ids"][0].tolist()
            # the last user turn's end: the final <|im_end|> (the question turn after it is left open)
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            st = max(i for i, t in enumerate(q_ids) if t == im_end)
            last = a.window - 1
            samples.append({"self": expected,  # lower = better, like the distance
                            "h": out.hidden_states[-1][0, st].float().cpu(),
                            "status": d_frame[last],
                            "return": sum(d_frame[last + 1:last + 1 + a.horizon]) / a.horizon})
    n = len(samples)
    cut = int(0.7 * n)
    tr, te = samples[:cut], samples[cut:]
    X = torch.stack([s["h"] for s in tr]).double()
    Xt = torch.stack([s["h"] for s in te]).double()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    row = {"checkpoint": a.checkpoint, "windows": n, "test": len(te)}
    for target in ("status", "return"):
        y = torch.tensor([s[target] for s in tr]).double()
        z = (X - mu) / sd
        w = torch.linalg.solve(z.T @ z + 100.0 * torch.eye(z.shape[1], dtype=z.dtype), z.T @ (y - y.mean()))
        head = (((Xt - mu) / sd) @ w + y.mean()).tolist()
        truth = [s[target] for s in te]
        row[f"self_vs_{target}"] = round(spearman([s["self"] for s in te], truth), 3)
        row[f"head_vs_{target}"] = round(spearman(head, truth), 3)
    print(json.dumps(row), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
