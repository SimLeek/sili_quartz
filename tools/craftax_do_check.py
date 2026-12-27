"""Can a finished Craftax run ever collect its first item? Read off the network, not waited for (user,
2026-12-26: some runs never fill the inventory bar, and playing until they do may take forever).

The inventory bar fills once an item is held, and the first item comes from DO facing a tree (wood) or grass
(a sapling, 10% a try). So the question is the largest p(DO) the policy gives on any frame the game can draw
with a tree (or grass) in front of the player:

- search (a lower bound on that largest p): backprop from DO's margin (its logit minus the log-sum-exp of the
  others) to the frame's pixels; the gradient scores every change of one view tile to another block (first
  order, per tile: its texture minus the current one, against the gradient); the top-k changes are rendered
  by the game and evaluated exactly, the best kept; repeat until none improves. Only frames the game draws:
  the 7 x 9 view tiles are blocks other than out-of-bounds (the player's tile its own sprite, the faced tile
  fixed to the target),
  daylight, no mobs, an empty inventory. The recurrent state is the one the frame itself settles to (the
  same frame K times from a reset: standing still in that scene).
- bound (an upper bound): interval bound propagation from every frame of that kind (each pixel between the
  least and largest value any block, or any player sprite, gives it; the inventory rows anything) through the
  embedding, the GRU (its state's box iterated from the reset to a fixed point: every state reachable on
  such frames) and the policy head. Sound but loose: informative only when small.

Every run also gets its ability fade (tools/ability_fade.py: each action family's share in the first and last
tenth of training), the only reading for examples/craftax_agent.py runs and the uniform policy.

A search maximum near 0 with a small bound is "never" (with these weights); a search maximum well above 0
means the scene that drives DO exists, and 1 / p is the expected wait once in it.

    python tools/craftax_do_check.py --run RUN_DIR --out OUT_DIR [--device cuda:0]

Runs of examples/craftax_ctec.py, GRU or hybrid core (the hybrid: the search only; no bound through attention
and normalization yet). examples/craftax_agent.py's network is not covered yet.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from ability_fade import fade  # noqa: E402
from sili_quartz.rl.action_probe import ibp, max_prob  # noqa: E402

TILE = 7


def load_net(run: Path, dev):
    import craftax_ctec as C

    args = json.loads((run / "log.jsonl").open().readline())["args"]
    size = int(args.get("layer_size", 512))
    if args.get("core", "gru") == "hybrid":
        net = C.HybridActorCritic(64 * 64 * 3, 17, size, args.get("init", "orthogonal"), int(args.get("layers", 4)),
                                  int(args.get("seed", 0))).to(dev)
    else:
        net = C.ActorCriticRNN(64 * 64 * 3, 17, size, args.get("act", "relu"), "orthogonal",
                               int(args.get("layers", 1))).to(dev)
    net.load_state_dict(torch.load(run / "final.pt", map_location=dev)["policy"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, args


class Scenes:
    """Frames the game draws for a 7 x 9 grid of blocks around the player (day, no mobs, empty inventory)."""

    def __init__(self, seed: int = 0, n_real: int = 4):
        import jax
        import jax.numpy as jnp
        from craftax.craftax_classic.constants import DIRECTIONS, OBS_DIM, Action, BlockType

        from sili_quartz.worlds.craftax import CraftaxWorlds

        self.jnp, self.BT = jnp, BlockType
        self.w = CraftaxWorlds(n_real, seed=seed)
        self.rows, self.cols = OBS_DIM
        self.do = Action.DO.value
        self.dirs = np.asarray(DIRECTIONS)
        st = self.w.state
        base = jax.tree_util.tree_map(lambda x: x[0], st)
        h, w = base.map.shape
        self.center = np.array([h // 2, w // 2])
        cl = {}
        for name in ("zombies", "skeletons", "cows", "arrows"):
            m = getattr(base, name)
            cl[name] = m.replace(mask=jnp.zeros_like(m.mask))
        self.base = base.replace(mob_map=jnp.zeros_like(base.mob_map), light_level=jnp.float32(1.0),
                                 player_position=jnp.asarray(self.center, base.player_position.dtype), **cl)
        self.real = []  # the views around each real world's spawn
        maps, pos = np.asarray(st.map), np.asarray(st.player_position)
        for m, p in zip(maps, pos):
            self.real.append(self._crop(m, p))
        self._render = jax.jit(jax.vmap(self.w.env.get_obs))
        # blocks a view tile can be (out-of-bounds only at the world's edge: left out of the search)
        self.blocks = [b.value for b in BlockType if b.name not in ("INVALID", "OUT_OF_BOUNDS")]
        self.names = {b.value: b.name.lower() for b in BlockType}

    def _crop(self, m, p):
        r0, c0 = p[0] - self.rows // 2, p[1] - self.cols // 2
        out = np.full((self.rows, self.cols), self.BT.OUT_OF_BOUNDS.value, np.int32)
        for i in range(self.rows):
            for j in range(self.cols):
                y, x = r0 + i, c0 + j
                if 0 <= y < m.shape[0] and 0 <= x < m.shape[1]:
                    out[i, j] = m[y, x]
        return out

    def facing_cell(self, d: int) -> tuple[int, int]:
        dy, dx = self.dirs[d]
        return self.rows // 2 + int(dy), self.cols // 2 + int(dx)

    def frames(self, views: np.ndarray, direction: int) -> np.ndarray:
        """views (N, rows, cols) block ids -> (N, 64, 64, 3) uint8, as the worlds give them."""
        jnp = self.jnp
        N = views.shape[0]
        big = np.tile(np.asarray(self.base.map)[None], (N, 1, 1))
        r0, c0 = self.center[0] - self.rows // 2, self.center[1] - self.cols // 2
        big[:, r0:r0 + self.rows, c0:c0 + self.cols] = views
        import jax
        sts = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (N,) + x.shape), self.base)
        sts = sts.replace(map=jnp.asarray(big, sts.map.dtype),
                          player_direction=jnp.full((N,), direction, sts.player_direction.dtype))
        return self.w._frames(self._render(sts))


def margin_and_p(net, frames_u8: torch.Tensor, K: int, do: int, grad: bool = False):
    """frames (N, 64, 64, 3) uint8 -> DO's margin and p(DO) after K steps of the same frame from a reset;
    with grad, also d margin / d frame (N, 64, 64, 3)."""
    x = (frames_u8.float() / 255.0).flatten(1)
    if grad:
        x.requires_grad_(True)
    N = x.shape[0]
    if hasattr(net, "decoder"):  # the hybrid: the frame K times from a fresh carry (attention sees all K)
        logits = net(x[None].expand(K, -1, -1), None, None)[0]
    else:
        h = torch.zeros(N, net.size * net.n_layers, device=x.device)
        logits, _, _, _ = net(x[None].expand(K, -1, -1), torch.zeros(K, N, dtype=torch.bool, device=x.device), h)
    lg = logits[-1]
    others = torch.cat([lg[:, :do], lg[:, do + 1:]], 1)
    m = lg[:, do] - torch.logsumexp(others, 1)
    p = torch.sigmoid(m)
    if not grad:
        return m.detach(), p.detach(), None
    (g,) = torch.autograd.grad(m.sum(), x)
    return m.detach(), p.detach(), g.view(N, 64, 64, 3)


def tile_of(img: torch.Tensor, i: int, j: int) -> torch.Tensor:
    return img[..., i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE, :]


def search(net, sc: Scenes, direction: int, target: int, start: np.ndarray, K: int, top_k: int, rounds: int, dev):
    fi, fj = sc.facing_cell(direction)
    pi, pj = sc.rows // 2, sc.cols // 2
    view = start.copy()
    view[fi, fj] = target
    # each block's tile texture (as drawn at a free cell)
    tex_frames = torch.from_numpy(sc.frames(np.stack([np.full_like(view, b) for b in sc.blocks]), direction)).to(dev)
    ti, tj = (0, 0) if (fi, fj) != (0, 0) and (pi, pj) != (0, 0) else (0, 1)
    tex = tile_of(tex_frames, ti, tj).float() / 255.0  # (B, 7, 7, 3)
    cur = torch.from_numpy(sc.frames(view[None], direction)).to(dev)
    m, p, g = margin_and_p(net, cur, K, sc.do, grad=True)
    p0, history = float(p[0]), [float(p[0])]
    free = [(i, j) for i in range(sc.rows) for j in range(sc.cols) if (i, j) not in ((fi, fj), (pi, pj))]
    for _ in range(rounds):
        cf = cur[0].float() / 255.0
        gains = []
        for (i, j) in free:
            gt, ct = tile_of(g[0], i, j), tile_of(cf, i, j)
            gain = ((tex - ct[None]) * gt[None]).sum((1, 2, 3))  # (B,)
            for b_idx, b in enumerate(sc.blocks):
                if b != view[i, j]:
                    gains.append((float(gain[b_idx]), i, j, b))
        gains.sort(reverse=True)
        cands = gains[:top_k]
        if not cands:
            break
        views = np.stack([view] * len(cands))
        for n, (_, i, j, b) in enumerate(cands):
            views[n, i, j] = b
        fr = torch.from_numpy(sc.frames(views, direction)).to(dev)
        mm, pp, _ = margin_and_p(net, fr, K, sc.do)
        best = int(torch.argmax(mm))
        if float(mm[best]) <= float(m[0]) + 1e-6:
            break
        view = views[best]
        cur = fr[best:best + 1]
        m, p, g = margin_and_p(net, cur, K, sc.do, grad=True)
        history.append(float(p[0]))
    return {"p_start": p0, "p_best": float(p[0]), "margin_best": float(m[0]), "rounds": len(history) - 1,
            "view": [[sc.names[int(b)] for b in row] for row in view]}, cur[0].cpu().numpy()


@torch.no_grad()
def bound(net, sc: Scenes, direction_frames: list[np.ndarray], target: int, dev, iters: int = 500) -> float:
    """Upper bound of p(DO) over every day, mob-free frame with the target faced (any direction)."""
    lo = torch.full((64, 64, 3), 1.0, device=dev)
    hi = torch.zeros(64, 64, 3, device=dev)
    for d, fr in direction_frames:  # fr: (B, 64, 64, 3) uint8, every block everywhere but the faced cell
        f = torch.from_numpy(fr).to(dev).float() / 255.0
        lo, hi = torch.minimum(lo, f.min(0).values), torch.maximum(hi, f.max(0).values)
    inv0 = sc.rows * TILE
    lo[inv0:], hi[inv0:] = 0.0, 1.0  # the inventory rows: anything
    xl, xh = ibp(torch.nn.Sequential(net.emb, net.emb_act), lo.flatten(), hi.flatten())
    cells = [net.gru, *net.gru_more]
    H = [(torch.zeros(net.size, device=dev), torch.zeros(net.size, device=dev)) for _ in cells]

    def gru_box(cell, il, ih, hl, hh):
        Wi, Wh, bi, bh = cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh
        gil, gih = ibp(torch.nn.Sequential(_Lin(Wi, bi)), il, ih)
        ghl, ghh = ibp(torch.nn.Sequential(_Lin(Wh, bh)), hl, hh)
        s = cell.hidden_size
        r = (torch.sigmoid(gil[:s] + ghl[:s]), torch.sigmoid(gih[:s] + ghh[:s]))
        nh = (ghl[2 * s:], ghh[2 * s:])
        corners = torch.stack([r[0] * nh[0], r[0] * nh[1], r[1] * nh[0], r[1] * nh[1]])
        n = (torch.tanh(gil[2 * s:] + corners.min(0).values), torch.tanh(gih[2 * s:] + corners.max(0).values))
        return torch.minimum(n[0], hl), torch.maximum(n[1], hh)  # (1 - z) n + z h: between n and h

    for _ in range(iters):
        il, ih = xl, xh
        new = []
        for cell, (hl, hh) in zip(cells, H):
            nl, nh_ = gru_box(cell, il, ih, hl, hh)
            nl, nh_ = torch.minimum(nl, hl), torch.maximum(nh_, hh)  # every state reachable so far
            new.append((nl, nh_))
            il, ih = nl, nh_
        done = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(new, H))
        H = new
        if done:
            break
    al, ah = ibp(net.actor, *H[-1])
    return float(max_prob(al, ah)[sc.do])


class _Lin(torch.nn.Linear):
    def __init__(self, W, b):
        torch.nn.Module.__init__(self)
        self.weight, self.bias = W, b
        self.in_features, self.out_features = W.shape[1], W.shape[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=16, help="K: the frame repeated K times from a reset")
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fade-only", action="store_true", help="only the ability fade (no network check)")
    a = ap.parse_args()
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    # ability fade (tools/ability_fade.py), from the training log: every run gets it
    fd = fade(a.run)
    print(json.dumps({"fade": fd}), flush=True)
    args = json.loads((a.run / "log.jsonl").open().readline())["args"]
    ck = a.run / "final.pt"
    agent = "learner" in args or (ck.exists() and "policy" not in torch.load(ck, map_location="cpu", mmap=True,
                                                                              weights_only=False))
    if agent or not ck.exists() or a.fade_only:  # the agent's network (examples/craftax_agent.py) or none
        f = a.out / "do_check.json"
        old = json.loads(f.read_text()) if f.exists() else {"run": str(a.run), "targets": None}
        f.write_text(json.dumps(old | {"fade": fd}, indent=1))  # an earlier network check kept
        return
    net, args = load_net(a.run, dev)
    sc = Scenes(seed=a.seed)
    rng = np.random.default_rng(a.seed)
    starts = {"grass": np.full((sc.rows, sc.cols), sc.BT.GRASS.value, np.int32),
              "random": rng.choice(sc.blocks, (sc.rows, sc.cols)).astype(np.int32)}
    for k, v in enumerate(sc.real):
        starts[f"real{k}"] = v
    res = {"run": str(a.run), "args": {k: args.get(k) for k in ("method", "critic", "act", "layer_size", "layers",
                                                                 "drives", "tonic", "energy", "twitch")},
           "fade": fd, "targets": {}}
    for tname in ("tree", "grass"):
        target = getattr(sc.BT, tname.upper()).value
        best, out = None, []
        dir_frames = []
        for d in range(1, len(sc.dirs)):
            if tuple(sc.dirs[d]) == (0, 0):
                continue
            fi, fj = sc.facing_cell(d)
            views = []
            for b in sc.blocks:
                v = np.full((sc.rows, sc.cols), b, np.int32)
                v[fi, fj] = target
                views.append(v)
            dir_frames.append((d, sc.frames(np.stack(views), d)))
            for sname, start in starts.items():
                r, frame = search(net, sc, d, target, start, a.steps, a.top_k, a.rounds, dev)
                r.update(direction=d, start=sname)
                out.append({k: v for k, v in r.items() if k != "view"})
                if best is None or r["p_best"] > best[0]["p_best"]:
                    best = (r, frame)
        ub = None if hasattr(net, "decoder") else bound(net, sc, dir_frames, target, dev)  # no IBP through attention yet
        np.save(a.out / f"best_frame_{tname}.npy", best[1])
        res["targets"][tname] = {"p_best": best[0]["p_best"], "expected_wait": (1.0 / best[0]["p_best"]
                                 if best[0]["p_best"] > 0 else math.inf), "bound": ub, "best": best[0],
                                 "searches": out}
        print(json.dumps({"target": tname, "p_best": best[0]["p_best"], "bound": ub,
                          "p_start_median": float(np.median([o["p_start"] for o in out]))}), flush=True)
    (a.out / "do_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
