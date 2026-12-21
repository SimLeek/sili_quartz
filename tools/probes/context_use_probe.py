"""How far back does the model use its input? Frame-swap influence by distance, per checkpoint (GPU).

    python tools/probes/context_use_probe.py --ref RUN --out ctx.jsonl [--turns 30 --windows 12] CHECKPOINT ...

Question (user, 2026-12-13): the agent seems to "experience time too fast" (bunny hops, quick menu flicks);
the learner backpropagates through one turn at a time, so nothing trains the model to keep information
for later turns. If so, training should change how the model uses recent input but not how far back it
reaches. For windows of --turns consecutive turns of a run (frames and actions replayed), the frame k
turns before the last is replaced by a frame from elsewhere in the run, and the change in the last turn's
action-token distributions is measured: mean KL(original || swapped) over its action positions, for each
k. One forward over the whole window (the actor's 21-turn attention window is not applied here, so this
is the influence through attention and recurrence together; it shows the reach, not which path carries
it). Same windows and swap frames for every checkpoint.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from gamescaling_trainer import assistant_content, read_rows  # noqa: E402

from sili_quartz.rl.actor_objective import turn_positions  # noqa: E402
from sili_quartz.rl.continual import load_checkpoint  # noqa: E402
from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="'base' or checkpoint files")
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--turns", type=int, default=30)
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--ks", default="1,2,3,5,8,12,16,20,24,28")
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    rows = read_rows(a.ref / "actor.jsonl", a.ref / "replay")
    T = a.turns
    ks = [int(k) for k in a.ks.split(",") if int(k) < T]
    ok = [i for i in range(len(rows) - T) if rows[i + T - 1]["n"] - rows[i]["n"] == T - 1]
    rng = random.Random(a.seed)
    starts = rng.sample(ok, min(a.windows, len(ok)))
    far = {s: rows[rng.randrange(len(rows))]["n"] for s in starts}  # the swap-in frame for each window

    def render(win, swap_at=None, swap_n=None):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for j, r in enumerate(win):
            n = swap_n if j == swap_at else r["n"]
            img = Image.open(a.ref / "replay" / f"{n:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    for ck in a.checkpoints:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
        if ck != "base":
            load_checkpoint(model, ck)
        kl = {k: [] for k in ks}
        with torch.no_grad():
            for s0 in starts:
                win = rows[s0:s0 + T]
                inp = render(win)
                ids = inp["input_ids"][0].tolist()
                turns = turn_positions(ids, tok, prefill="<|action_start|")
                if len(turns) != T:
                    continue
                pos = torch.tensor([p - 1 for p in turns[-1]["action"]], device=a.device)
                base_lp = model(**inp).logits[0, pos].float().log_softmax(-1)
                for k in ks:
                    inp2 = render(win, swap_at=T - 1 - k, swap_n=far[s0])
                    if inp2["input_ids"].shape != inp["input_ids"].shape:
                        continue  # a different frame size changes the token count: positions would not align
                    lp2 = model(**inp2).logits[0, pos].float().log_softmax(-1)
                    kl[k].append(float((base_lp.exp() * (base_lp - lp2)).sum(-1).mean()))
        row = {"checkpoint": ck if ck == "base" else Path(ck).stem, "ref": str(a.ref),
               "kl_by_distance": {k: (round(sum(v) / len(v), 5) if v else None) for k, v in kl.items()},
               "windows": len(starts)}
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
