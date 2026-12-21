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

The profile (review of 2026-12-13): h > 0 and E > 0 at lag 1 is an open quadrant, and a loop plus a little noise
is inside it (bend_proofs/interestingness law 17). `profile` gives h(k) = H(next | previous k) for k = 0..K
from block entropies counted within segments only, E(K) = H(K) - K h(K) (the finite-K excess entropy,
Crutchfield & Feldman 2003), and both again on the same segments shuffled (iid with the same symbol counts:
true h(K) = H(1), E = 0, so they measure the estimator's bias at this length and alphabet). h(k) cannot rise
with k, so the minimum over k <= K is h(K): a noisy loop has h(1) well above h(K) ~ 0; noise has
h(K) ~ h_iid(K) and E(K) ~ E_iid(K). `--windows W` reports it over sliding windows of W decisions (half
overlapping) instead of quarters, so a short loop is not averaged into a quarter.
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


def block_entropy(seqs: list[list], L: int) -> float:
    """H of the length-L blocks, counted within each sequence only (no block crosses a segment boundary)."""
    if L == 0:
        return 0.0
    c = Counter(tuple(s[i:i + L]) for s in seqs for i in range(len(s) - L + 1))
    return entropy(c)


def profile(seqs: list[list], K: int = 4, shuffles: int = 10, seed: int = 0) -> dict:
    """h(k) for k = 0..K (h(0) = H(1)), E(K) = H(K) - K h(K), and h(K), E(K) of the segments shuffled
    (h_iid, E_iid: the estimator's bias), all in bits, counts summed over segments."""
    def stats(ss):
        H = [block_entropy(ss, L) for L in range(K + 2)]
        h = [H[k + 1] - H[k] for k in range(K + 1)]
        return h, H[K] - K * h[K]
    h, E = stats(seqs)
    rng = random.Random(seed)
    hi, Ei = [], []
    for _ in range(shuffles):
        a_, b_ = stats([rng.sample(list(s), len(s)) for s in seqs])
        hi.append(a_[K])
        Ei.append(b_)
    return {"h": [round(x, 4) for x in h], "E": round(E, 4), "h_iid": round(sum(hi) / len(hi), 4),
            "E_iid": round(sum(Ei) / len(Ei), 4)}


def windows(seq: list, W: int, K: int) -> list[dict]:
    """profile over sliding windows of W steps, half overlapping."""
    return [profile([seq[i:i + W]], K, shuffles=5) for i in range(0, len(seq) - W + 1, max(1, W // 2))]


def window_summary(ws: list[dict], K: int) -> str:
    """Quantiles of r = h(K) / h_iid(K) (0: deterministic at depth K, 1: no more predictable than iid) and of
    E(K) - E_iid(K); and the share of windows near-deterministic at K (r < 1/4) that still look surprising at
    lag 1 (h(1) / h_iid >= 1/4): loops the lag-1 quadrant would call interesting."""
    if not ws:
        return "no windows"
    n_all = len(ws)
    # valid: the estimator recovers an iid process's true h(K) = H(1) on this window's own shuffle, within 20%
    # (with sparse K-grams h(K) collapses toward 0 for real and shuffled data alike, and r means nothing)
    ws = [w for w in ws if w["h"][0] > 0 and w["h_iid"] >= 0.8 * w["h"][0]]
    if not ws:
        return f"{n_all} windows, none valid (K-grams too sparse: longer windows or smaller K)"
    r = sorted(w["h"][K] / w["h_iid"] if w["h_iid"] > 0 else 0.0 for w in ws)
    e = sorted(w["E"] - w["E_iid"] for w in ws)
    q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]  # noqa: E731
    det = [w for w in ws if (w["h"][K] / w["h_iid"] if w["h_iid"] > 0 else 0.0) < 0.25]
    fake = [w for w in det if w["h_iid"] > 0 and w["h"][1] / w["h_iid"] >= 0.25]
    return (f"{len(ws)}/{n_all} windows valid; r(K) q10/50/90 {q(r, .1):.2f}/{q(r, .5):.2f}/{q(r, .9):.2f}; "
            f"E-E_iid q10/50/90 {q(e, .1):.2f}/{q(e, .5):.2f}/{q(e, .9):.2f}; "
            f"near-deterministic {len(det) / len(ws):.0%}, of which lag-1 surprising {len(fake) / len(ws):.0%}")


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


def coarse_actions(run: Path) -> list:
    """16 symbols per decision: mouse moved (any axis >= 3), any of W/A/S/D, Space, a mouse button. The full
    acting alphabet (hundreds of symbols, ~6.5 bits) is too large for history depth > 1 with plug-in
    counts; this one keeps movement, jumping and clicking, which is what a bunny hop or a click loop is."""
    rows = [json.loads(l) for l in open(run / "actor.jsonl") if l.startswith('{"t"')]
    out = []
    for r in rows:
        t = r["text"].replace("<|action_start|>", "").replace("<|action_end|>", "")
        parts = [p.strip() for p in t.split(";")]
        try:
            dx, dy, _ = [float(x) for x in parts[0].split()]
        except ValueError:
            dx = dy = 0.0
        keys = {k for p in parts[1:] for k in p.split()}
        out.append((abs(dx) >= 3 or abs(dy) >= 3, bool(keys & {"W", "A", "S", "D"}), "Space" in keys,
                    bool(keys & {"LB", "RB", "MB"})))
    return out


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
    from sili_quartz.rl.actor_objective import layer_group_bounds, turn_positions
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
        gb = layer_group_bounds(L, 8)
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
                        traj.append(torch.stack([torch.stack([hs[1 + l][0, st] for l in range(gb[g_], gb[g_ + 1])]).mean(0)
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
                # blocks within each segment only, counts summed over segments (until 2026-12-13 the
                # segments were joined by never-repeating separators, whose singleton pairs raised h)
                pf = profile(seqs, K=3, shuffles=20)
                out_rows.append({"checkpoint": ck if ck == "base" else Path(ck).stem, "class": cls,
                                 "group": g_, "h": round(pf["h"][1], 3), "h3": round(pf["h"][3], 3),
                                 "E": round(pf["E"] - pf["E_iid"], 3), "profile": pf, "segments": len(seqs)})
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
    for v in ("acting", "acting16", "observing"):
        s = sub.add_parser(v)
        s.add_argument("runs", nargs="+", type=Path)
        s.add_argument("--windows", type=int, default=0, help="sliding windows of this many decisions (0: quarters)")
        s.add_argument("--k", type=int, default=4, help="history depth K of the profile")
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
        seq = {"acting": actions, "acting16": coarse_actions, "observing": frames}[a.view](run)
        if a.windows:
            print(f"{run.name:>14} {a.view}: " + window_summary(windows(seq, a.windows, a.k), a.k))
            continue
        print(f"{run.name:>14} {a.view}: " + " | ".join(f"h {h:.2f} h3 {h3:.2f} E {e:.2f}" for h, e, h3 in quarters(seq)))


if __name__ == "__main__":
    main()
