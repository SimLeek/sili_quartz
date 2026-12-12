"""Interestingness of a run in three views: being, acting, observing (bend_proofs/interestingness).

    python tools/probes/interest_probe.py acting  RUN [RUN ...]
    python tools/probes/interest_probe.py observing RUN [RUN ...]
    python tools/probes/interest_probe.py being --ref RUN --out being.jsonl CHECKPOINT [CHECKPOINT ...]   (GPU)

Per quarter of a run, for a symbol sequence over time: h = H(next | previous), the entropy rate (new
information per step), and E = I(previous ; next) minus its mean over 20 shuffles of the same quarter
(lag-1 excess entropy; the shuffle removes the estimator's bias), in bits. Interesting needs both: constant
processes and loops have h ~ 0, noise has E ~ 0 (the laws).

- acting: one symbol per decision: coarse mouse (per axis 0, +-small, +-large) x the key set pressed (the
  30 most common sets, the rest pooled).
- observing: one symbol per decision frame: no change / small change / large change between consecutive
  frames (mean |gray difference| on a 16x9 thumbnail below 1, below 8, above), and for large changes the
  scene cluster it lands in (k-means, 16 clusters, fit on the run's frames). A still or slowly drifting
  screen is then nearly constant, so drift does not count as structure.
Also h3 = H(next | previous 3): a loop longer than one step shows as h3 well below h.
- being: the model's own activity. Runs of SEG consecutive decisions, each turn replayed with the W - 1
  before it through each checkpoint; per layer group (8 groups), the hidden state at the user turn's end,
  projected to 8 dims by a fixed random projection and clustered (16 clusters, fit per group over every
  checkpoint's states, so all checkpoints use the same symbols). The same frames for every checkpoint:
  segments from gameplay and from menus (tools/behavior_stats.frame_class), reported separately.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))


def entropy(c: Counter) -> float:
    n = sum(c.values())
    return -sum(v / n * math.log2(v / n) for v in c.values()) if n else 0.0


def h_and_e(seq: list, shuffles: int = 20) -> tuple[float, float]:
    """(entropy rate, lag-1 mutual information minus the shuffled mean), bits per step."""
    if len(seq) < 3:
        return float("nan"), float("nan")
    pairs = Counter(zip(seq, seq[1:]))
    prev, nxt = Counter(seq[:-1]), Counter(seq[1:])
    h = entropy(pairs) - entropy(prev)
    mi = entropy(prev) + entropy(nxt) - entropy(pairs)
    sh = []
    for r in range(shuffles):
        t = list(seq)
        random.Random(r).shuffle(t)
        p2 = Counter(zip(t, t[1:]))
        sh.append(entropy(Counter(t[:-1])) + entropy(Counter(t[1:])) - entropy(p2))
    return h, mi - sum(sh) / len(sh)


def h_k(seq: list, k: int) -> float:
    """Entropy rate on a k-step history, H(next | previous k) = H((k+1)-grams) - H(k-grams), in bits. A loop's
    falls to 0 once k reaches its period; an interesting process's does not (bend_proofs/interestingness).
    Plug-in, so it is biased low when k-grams are sparse: compare runs at equal k and length."""
    if len(seq) <= k + 1:
        return float("nan")
    grams = lambda m: Counter(tuple(seq[i:i + m]) for i in range(len(seq) - m + 1))  # noqa: E731
    return entropy(grams(k + 1)) - entropy(grams(k))


def quarters(seq: list) -> list[tuple[float, float, float]]:
    q = len(seq) // 4
    return [(*h_and_e(seq[i * q:(i + 1) * q]), h_k(seq[i * q:(i + 1) * q], 3)) for i in range(4)]


def kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), min(k, len(X)), replace=False)].copy()
    for _ in range(iters):
        lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(len(C)):
            if (lab == j).any():
                C[j] = X[lab == j].mean(0)
    return ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1), C


def actions(run: Path) -> list:
    rows = [json.loads(l) for l in open(run / "actor.jsonl") if l.startswith('{"t"')]
    raw = []
    for r in rows:
        t = r["text"].replace("<|action_start|>", "").replace("<|action_end|>", "")
        parts = [p.strip() for p in t.split(";")]
        try:
            dx, dy, _ = [float(x) for x in parts[0].split()]
        except ValueError:
            dx = dy = 0.0
        b = lambda v: 0 if abs(v) < 3 else (1 if abs(v) < 60 else 2) * (1 if v > 0 else -1)  # noqa: E731
        raw.append(((b(dx), b(dy)), tuple(sorted({k for p in parts[1:] for k in p.split()}))))
    top = {k for k, _ in Counter(k for _, k in raw).most_common(30)}
    return [(m, k if k in top else ("other",)) for m, k in raw]


def frames(run: Path) -> list:
    from PIL import Image

    rows = [json.loads(l) for l in open(run / "actor.jsonl") if l.startswith('{"t"')]
    thumbs = []
    for r in rows:
        p = run / "replay" / f"{r['n']:06d}.jpg"
        if p.exists():
            thumbs.append(np.asarray(Image.open(p).convert("L").resize((16, 9)), np.float32).ravel())
    X = np.stack(thumbs)
    lab, _ = kmeans(X / 255.0, 16)
    seq = []
    for i in range(1, len(X)):
        d = float(np.abs(X[i] - X[i - 1]).mean())
        seq.append("none" if d < 1 else "small" if d < 8 else ("large", int(lab[i])))
    return seq


def being(a) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    from behavior_stats import frame_class
    from gamescaling_trainer import assistant_content, read_rows
    from sili_quartz.rl.actor_objective import turn_positions
    from sili_quartz.rl.continual import load_checkpoint
    from sili_quartz.streaming.gamescaling import MINECRAFT_KEYS, MINECRAFT_RULES, USER_TEXT, build_system_prompt

    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    system = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    rows = read_rows(a.ref / "actor.jsonl", a.ref / "replay")
    W, SEG = a.window, a.seg
    rng = random.Random(a.seed)
    # segments of SEG consecutive decisions (plus W - 1 before), all in gameplay or all in menus
    segs: dict[str, list[int]] = {"play": [], "menu": []}
    cands = [i for i in range(W, len(rows) - SEG) if rows[i + SEG - 1]["n"] - rows[i - W + 1]["n"] == SEG + W - 2]
    rng.shuffle(cands)
    for i in cands:
        cl = {frame_class(a.ref / "replay" / f"{rows[i + j]['n']:06d}.jpg") for j in range(0, SEG, max(1, SEG // 4))}
        if len(cl) == 1 and (c := cl.pop()) in segs and len(segs[c]) < a.segments:
            segs[c].append(i)
        if all(len(v) >= a.segments for v in segs.values()):
            break

    def render(win):
        msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}]
        for r in win:
            img = Image.open(a.ref / "replay" / f"{r['n']:06d}.jpg").convert("RGB")
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": img}]})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_content(r)}]})
        return proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt").to(a.device)

    states: dict = {}  # (checkpoint, class, segment) -> (SEG, 8 groups, d) projected states
    proj = None
    for ck in a.checkpoints:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32).to(a.device).eval()
        if ck != "base":
            load_checkpoint(model, ck)
        L = model.config.text_config.num_hidden_layers
        per = L // 8
        if proj is None:
            g = torch.Generator().manual_seed(a.seed)
            proj = torch.randn(model.config.text_config.hidden_size, 8, generator=g).to(a.device) / 8.0
        for cls, starts in segs.items():
            for si, s0 in enumerate(starts):
                traj = []
                with torch.no_grad():
                    for j in range(SEG):
                        win = rows[s0 + j - W + 1:s0 + j + 1]
                        inp = render(win)
                        ids = inp["input_ids"][0].tolist()
                        turns = turn_positions(ids, tok, prefill="<|action_start|")
                        st = turns[-1]["state"]
                        hs = model(**inp, output_hidden_states=True, logits_to_keep=1).hidden_states
                        traj.append(torch.stack([torch.stack([hs[1 + l][0, st] for l in range(g_ * per, (g_ + 1) * per)]).mean(0)
                                                 for g_ in range(8)]).float() @ proj)
                states[(ck, cls, si)] = torch.stack(traj).cpu().numpy()
        del model
        torch.cuda.empty_cache()
    out_rows = []
    for g_ in range(8):  # cluster each layer group over every checkpoint's states: one shared alphabet
        X = np.concatenate([v[:, g_] for v in states.values()])
        _, C = kmeans(X, 16, seed=a.seed)
        for ck in a.checkpoints:
            for cls in segs:
                seqs = []
                for si in range(len(segs[cls])):
                    x = states[(ck, cls, si)][:, g_]
                    seqs.append(((x[:, None, :] - C[None]) ** 2).sum(-1).argmin(1).tolist())
                # pairs within each segment only: join with a separator symbol that never repeats
                seq, sep = [], 0
                for s_ in seqs:
                    seq += s_ + [f"|{sep}"]
                    sep += 1
                h, e = h_and_e(seq)
                out_rows.append({"checkpoint": ck if ck == "base" else Path(ck).stem, "class": cls,
                                 "group": g_, "h": round(h, 3), "h3": round(h_k(seq, 3), 3), "E": round(e, 3),
                                 "segments": len(seqs)})
    with open(a.out, "a") as fh:
        for r in out_rows:
            fh.write(json.dumps(r) + "\n")
    for ck in a.checkpoints:
        for cls in segs:
            rr = [r for r in out_rows if r["checkpoint"] == (ck if ck == "base" else Path(ck).stem) and r["class"] == cls]
            print(f"{rr[0]['checkpoint']:>12} {cls:>4}: " + " ".join(f"g{r['group']} {r['h']:.2f}/{r['E']:.2f}" for r in rr))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="view", required=True)
    for v in ("acting", "observing"):
        s = sub.add_parser(v)
        s.add_argument("runs", nargs="+", type=Path)
    b = sub.add_parser("being")
    b.add_argument("checkpoints", nargs="+")
    b.add_argument("--ref", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--segments", type=int, default=6, help="per class")
    b.add_argument("--seg", type=int, default=40, help="consecutive decisions per segment")
    b.add_argument("--window", type=int, default=4)
    b.add_argument("--model", default=os.path.expanduser("~/models/GameScaling-0.8B-work"))
    b.add_argument("--device", default="cuda:0")
    b.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.view == "being":
        being(a)
        return
    for run in a.runs:
        seq = actions(run) if a.view == "acting" else frames(run)
        print(f"{run.name:>14} {a.view}: " + " | ".join(f"h {h:.2f} h3 {h3:.2f} E {e:.2f}" for h, e, h3 in quarters(seq)))


if __name__ == "__main__":
    main()
