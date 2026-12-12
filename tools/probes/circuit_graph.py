"""Graph measures of which units a network routes each input through (layer probe v4).

Why (user, 2026-12-08): the correlation-matrix width counts linear directions of variance; a circuit
whose units matter only in the right combination of inputs (an AND, a gate on a path) carries little
correlation mass, and a unit that is active but feeds nothing still adds width. The on-frequency
("rarely on") cannot tell a dead unit from a rare combination detector either.

Per input token, unit i's contribution to what the layer writes is c_i = |a_i| * |W_out[:, i]| (its
activation times the norm of its output weights: zero for a unit that feeds nothing). The token's
route through the layer is its nucleus: the fewest units carrying at least MASS of the token's total
contribution (the units that carry the majority of what is written). From the routes:

- dead: never in any token's route (inactive, or active but feeding nothing).
- conditional: in a route, but on < 1 % of tokens (a rare combination detector, not dead).
- distinct units: the routes define a unit graph, an edge where two units' token sets overlap by
  Jaccard >= SAME (they are routed on the same tokens); distinct units = its connected components
  among the units ever routed. Duplicates merge; a combination unit (routed on a subset of its
  inputs' tokens) stays its own unit. (A partial-overlap diversity, n^2 / sum J, was tried first and
  failed the planted check: it counted independent co-occurring units and subset units as partly the
  same, tools/sims/planted_circuits.py.)
- distinct routes: the same over tokens: tokens whose routes overlap by >= SAME take the same route;
  routes are clustered greedily (each token joins the first earlier route it matches) and the
  effective number is exp(entropy) of the cluster sizes. Up to the number of tokens: compare at
  equal samples.
- distinct paths: routes as edge sets across consecutive layers (a token uses edge (i, j) when i is
  in its route at layer l and j at l + 1): two tokens share an edge only when they share units in
  both layers, so this counts distinct combinations through depth. |E_x & E_y| =
  sum_l |N_x^l & N_y^l| * |N_x^l+1 & N_y^l+1|.
"""

from __future__ import annotations

import torch

MASS = 0.5  # nucleus: the units carrying the majority of a token's contribution
CONDITIONAL_FREQ = 0.01
SELF_FRAC = 0.5  # a unit is on a route where it gives at least half its own peak contribution
SAME = 0.9  # Jaccard overlap at which two units (or routes) count as the same (as DUP_CORR = 0.9)


def contributions(acts: torch.Tensor, w_out: torch.Tensor) -> torch.Tensor:
    """acts (tokens, units): the activations fed to the output Linear; w_out (out, units) its weight."""
    return acts.abs().float() * w_out.float().norm(dim=0)


def nucleus(c: torch.Tensor, mass: float = MASS) -> torch.Tensor:
    """c (tokens, units) >= 0 -> bool (tokens, units): per token the fewest units whose contribution
    sums to >= mass of the token's total, plus every unit tied with the smallest of them (units of
    equal contribution are all in or all out; sort order must not split duplicates). A token with
    total 0 has an empty route."""
    v, _ = c.sort(dim=1, descending=True)
    cum = v.cumsum(1)
    tot = cum[:, -1:]
    keep = ((cum - v) < mass * tot) & (tot > 0)  # mass of the higher-ranked units still short
    k = keep.sum(1, keepdim=True).clamp_min(1)
    edge = v.gather(1, k - 1)  # the smallest kept contribution
    return (c >= edge) & (tot > 0)


def self_routes(c: torch.Tensor, alive: torch.Tensor, frac: float = SELF_FRAC) -> torch.Tensor:
    """c (tokens, units) -> bool: unit i is on a token's route when its contribution there is at least
    frac of its own peak over these tokens, and it is alive (ever in a nucleus). Each unit is judged
    against itself, so near-duplicates (which track each other) stay together; the nucleus, where
    units compete per token, splits them at its boundary (the planted check with weight jitter)."""
    peak = c.amax(0, keepdim=True)
    return (c >= frac * peak) & (peak > 0) & alive[None, :]


def jaccard(inter: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    union = sizes[:, None] + sizes[None, :] - inter
    return torch.where(union > 0, inter / union.clamp_min(1e-30), torch.zeros_like(inter))


def components(adj: torch.Tensor) -> int:
    """Connected components of a symmetric bool adjacency matrix (label propagation)."""
    n = adj.shape[0]
    if n == 0:
        return 0
    lab = torch.arange(n, device=adj.device)
    a = adj | torch.eye(n, dtype=torch.bool, device=adj.device)
    big = torch.full_like(a, n, dtype=lab.dtype)
    while True:
        new = torch.where(a, lab[None, :].expand(n, n), big).min(1).values
        if torch.equal(new, lab):
            return int(lab.unique().numel())
        lab = new


def clusters_eff(sim: torch.Tensor, valid: torch.Tensor) -> float:
    """Greedy clustering at sim >= SAME (each item joins the first earlier leader it matches), then
    exp(entropy) of the cluster sizes. Items with valid False (an empty route) are left out."""
    idx = torch.nonzero(valid).flatten().tolist()
    leaders: list[int] = []
    sizes: list[int] = []
    for t in idx:
        if leaders:
            row = sim[t, leaders]
            k = int(torch.argmax((row >= SAME).int()))
            if row[k] >= SAME:
                sizes[k] += 1
                continue
        leaders.append(t)
        sizes.append(1)
    if not sizes:
        return 0.0
    p = torch.tensor(sizes, dtype=torch.float64) / sum(sizes)
    return float(torch.exp(-(p * p.log()).sum()))


class RouteStats:
    """Streams one layer's routes; unit statistics over every token, route diversity over a sample."""

    def __init__(self, unit_gram: bool = True):
        self.unit_gram = unit_gram  # False: no (units, units) accumulator (the probe's 3,584-wide layers)
        self.count = None  # tokens on which each unit is in the route
        self.unit_inter = None  # (units, units) tokens shared by two units' routes
        self.tokens = 0
        self.sample: list[torch.Tensor] = []  # sampled tokens' routes (bool rows)

    def add(self, route: torch.Tensor, sample_idx: torch.Tensor | None = None) -> None:
        r = route.float()
        cnt = r.sum(0)
        self.count = cnt if self.count is None else self.count + cnt
        if self.unit_gram:
            gram = r.t() @ r
            self.unit_inter = gram if self.unit_inter is None else self.unit_inter + gram
        self.tokens += len(route)
        if sample_idx is not None:
            self.sample.append(route[sample_idx].cpu())

    def unit_summary(self) -> dict:
        freq = self.count / max(self.tokens, 1)
        return {"graph_dead": float((self.count == 0).float().mean()),
                "graph_conditional": float(((self.count > 0) & (freq < CONDITIONAL_FREQ)).float().mean()),
                "route_size": float(self.count.sum() / max(self.tokens, 1)),
                **({"units_distinct": self.distinct_units()} if self.unit_gram else {})}

    def distinct_units(self) -> int:
        size = self.unit_inter.diagonal().clone()
        ok = size > 0
        j = jaccard(self.unit_inter[ok][:, ok], size[ok])
        return components(j >= SAME)

    def sample_routes(self) -> torch.Tensor:
        return torch.cat(self.sample).float()


def self_units_distinct(q: torch.Tensor) -> int:
    """q (tokens, units) 0/1 self routes -> connected components of the units' overlap graph
    (Jaccard >= SAME) among units on any route."""
    size = q.sum(0)
    ok = size > 0
    return components(jaccard((q.t() @ q)[ok][:, ok], size[ok]) >= SAME)


def routes_eff(b: torch.Tensor) -> float:
    """b (tokens, units) float 0/1 routes -> effective number of distinct routes."""
    size = b.sum(1)
    return clusters_eff(jaccard(b @ b.t(), size), size > 0)


def paths_eff(bs: list[torch.Tensor]) -> float:
    """bs: per layer (tokens, units) routes of the same tokens -> effective number of distinct
    routes through depth, routes as edge sets between consecutive layers."""
    inters = [b @ b.t() for b in bs]
    sizes = [b.sum(1) for b in bs]
    inter = sum(inters[l] * inters[l + 1] for l in range(len(bs) - 1))
    size = sum(sizes[l] * sizes[l + 1] for l in range(len(bs) - 1))
    return clusters_eff(jaccard(inter, size), size > 0)
