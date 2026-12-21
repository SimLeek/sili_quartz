"""How far the online actor's merged fp16 weights drifted from the learner's (--lora-sync runs).

    python tools/probes/lora_drift.py RUN [--model ~/models/GameScaling-0.8B-work]

RUN/lora_learner_final.pt (learner: merged weights + current adapter, at its last packet) against
RUN/lora_actor_final.pt (actor: its weights after merging up to its last packet). Per matrix:
drift = ||W_actor - W_learner|| / ||W_learner - W0|| (W0: the base model), i.e. the error against
what was learned. A drift well below 1 means the stochastic-rounding merges track the learner and
an exact resync is not needed; near or above 1, the actor plays noticeably different weights.
Packets differing (seq) adds the learner's last updates to the drift.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    a = ap.parse_args()
    from transformers import Qwen3_5ForConditionalGeneration

    lr = torch.load(a.run / "lora_learner_final.pt", map_location="cpu")
    ac = torch.load(a.run / "lora_actor_final.pt", map_location="cpu")
    base = dict(Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).named_parameters())
    rows = []
    for n, wl in lr["weights"].items():
        if n not in ac["weights"] or n not in base:
            continue
        wl, wa, w0 = wl.float(), ac["weights"][n].float(), base[n].detach()
        learned = (wl - w0).norm()
        rows.append({"name": n, "drift": float((wa - wl).norm() / learned.clamp_min(1e-12)),
                     "learned_rel": float(learned / w0.norm())})
    d = [r["drift"] for r in rows]
    print(json.dumps({"run": a.run.name, "learner_seq": lr["seq"], "actor_seq": ac["seq"], "matrices": len(rows),
                      "drift_median": round(statistics.median(d), 4), "drift_max": round(max(d), 4),
                      "learned_rel_median": round(statistics.median(r["learned_rel"] for r in rows), 6)}))
    for r in sorted(rows, key=lambda r: -r["drift"])[:5]:
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}))


if __name__ == "__main__":
    main()
