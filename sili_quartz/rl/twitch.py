"""Output energy as twitches: integrate-and-fire on the actor's key and button columns, in seconds.

Why (user, 2026-12-11): the combination round sat in a menu for 91 minutes with a near-deterministic
policy; nothing on the output side ever acted without being chosen. Infants in active sleep twitch, and
the feedback from those twitches trains the body map. Per key column c, every decision, over its dt:

    e_c <- e_c + (drive - cost * use_c) * dt        use_c: share of the decision's key slots holding c

- e_c >= 2: **fire**, the next decision presses c once (one sub-step, about one 0.5 s twitch), e_c = 0;
- e_c <= -2: **exhausted**, the next decision cannot press c (a brief release), e_c = 0.

The two rates come from targets, not tuning:

- drive = 2 R / (60 n): the n columns together twitch R times a minute (human infants in active sleep,
  about 5-25 per minute over the whole body, mostly 7-15: Sokoloff et al. 2020, Dev. Psychobiol. 62:697);
- cost = drive + 2 / H: a column held without a break lasts H seconds before its first release. Minecraft
  resets a block's mining progress on release, so H must exceed the time to break what the agent mines
  first: a log by hand, 3 s; H = 6 s.

A twitched token is logged with the model's own log-probability (not the forced 1), so the learner credits
it as the agent's own action, as reafference would. About R tokens a minute; a small, stated bias.
"""

from __future__ import annotations

import math

import torch


def twitch_rates(rate_per_min: float, n_cols: int, hold_s: float) -> tuple[float, float]:
    """(drive, cost) per second for n_cols columns twitching rate_per_min times a minute together, and a
    held column releasing first after hold_s seconds."""
    assert rate_per_min > 0 and n_cols > 0 and hold_s > 0
    drive = 2.0 * rate_per_min / (60.0 * n_cols)
    return drive, drive + 2.0 / hold_s


class Twitch:
    """cols: one entry per key column, the indices (into the sampler's logits) of that key's single-token
    forms (a key name can be several vocabulary tokens, e.g. with and without a leading space). The
    sampler calls `adjust(logits)` at every position (after the grammar mask) and `took(idx)` with what it
    sampled; the actor calls `end_decision(used, dt)` after each decision, used keyed by column number."""

    def __init__(self, cols: list[list[int]], rate_per_min: float, hold_s: float, seed: int = 0):
        self.cols = [list(c) for c in cols]
        self.col_of = {i: k for k, c in enumerate(self.cols) for i in c}
        self.drive, self.cost = twitch_rates(rate_per_min, len(self.cols), hold_s)
        # start spread over [0, 2): columns fire at staggered times, not all at once after the first interval
        g = torch.Generator().manual_seed(seed)
        self.e = (torch.rand(len(self.cols), generator=g) * 2.0).tolist()
        self.pending: set[int] = set()   # fired columns: press once in this decision
        self.blocked: set[int] = set()   # exhausted columns: not pressed in this decision
        self.forced: list[int] = []      # columns this decision's twitches pressed (for the log)

    def adjust(self, logits: torch.Tensor) -> tuple[torch.Tensor, int | None]:
        """(logits with exhausted columns' tokens masked, a fired column's token to take here or None). A
        fired column is taken at the first position where the grammar allows one of its tokens; masking
        never removes every option."""
        if self.blocked:
            idx = torch.tensor([i for k in self.blocked for i in self.cols[k]], device=logits.device)
            keep = torch.isfinite(logits).clone()
            keep[idx] = False
            if bool(keep.any()):
                logits = logits.masked_fill(~keep, float("-inf"))
        for k in self.pending:
            for i in self.cols[k]:
                if math.isfinite(float(logits[i])):
                    return logits, i
        return logits, None

    def took(self, idx: int) -> None:
        k = self.col_of.get(idx)
        if k is not None and k in self.pending:
            self.pending.discard(k)
            self.forced.append(k)

    def end_decision(self, used: dict[int, float], dt: float, charge: bool = True,
                     scale: float = 1.0) -> tuple[list[int], list[int]]:
        """used: column -> share of the decision's key slots holding it. Steps every column by dt seconds;
        returns (columns that fire next decision, columns exhausted for it). charge False: no drive this
        decision (twitching gated off, e.g. while the agent is not trapped); scale: the drive's multiplier
        (a frustration burst's level, or the LC tonic scale). Use still tires held keys either way."""
        self.pending, self.blocked, self.forced = set(), set(), []
        fire, tired = [], []
        drive = self.drive * max(0.0, scale) if charge else 0.0
        for k in range(len(self.cols)):
            e = self.e[k] + (drive - self.cost * used.get(k, 0.0)) * dt
            if e >= 2.0:
                fire.append(k)
                e = 0.0
            elif e <= -2.0:
                tired.append(k)
                e = 0.0
            self.e[k] = e
        self.pending, self.blocked = set(fire), set(tired)
        return fire, tired


class FrustrationBursts:
    """Twitch drive from frustration, as extinction bursts (bend_proofs-free; numbers from the literature,
    docs/results/2026-12-13-frustration-twitch.md):

    - a burst starts when frustration starts (bursts sit in the first minute of extinction: Katz & Lattal
      2020, 21 of 106 in the first minute, 0 of 106 over a whole session) and its level decays with
      tau_s = 60 s;
    - each further burst in the same frustration episode is decay_per_burst = 0.6 x the previous one
      (session-level extinction responding 120 -> 51 -> 33 -> 20, ratios ~0.4-0.65: Fisher et al. 2022);
    - the episode, and the amplitude, resets after reset_s = 3 tau of no frustration (the level is then
      e^-3 of a burst's start: spontaneous recovery).

    `update(frustrated, now)` -> (level, new burst record or None). Levels of overlapping bursts add."""

    def __init__(self, tau_s: float = 60.0, decay_per_burst: float = 0.6, reset_s: float = 180.0):
        self.tau_s, self.decay, self.reset_s = tau_s, decay_per_burst, reset_s
        self.bursts: list[dict] = []
        self.next_id, self.episode_index, self.was, self.last_frustrated = 0, 0, False, None

    def update(self, frustrated: bool, now: float, trigger: float | None = None) -> tuple[float, dict | None]:
        new = None
        if frustrated:
            if self.last_frustrated is not None and now - self.last_frustrated > self.reset_s:
                self.episode_index = 0  # a stretch without frustration: amplitude resets
            if not self.was:  # onset: a burst
                new = {"id": self.next_id, "start": round(now, 2), "index": self.episode_index,
                       "amp": round(self.decay ** self.episode_index, 4), "trigger": trigger}
                self.bursts.append(new)
                self.next_id += 1
                self.episode_index += 1
            self.last_frustrated = now
        self.was = frustrated
        self.bursts = [b for b in self.bursts if now - b["start"] < 10 * self.tau_s]
        level = sum(b["amp"] * math.exp(-(now - b["start"]) / self.tau_s) for b in self.bursts)
        return level, new

    def active_id(self, now: float) -> int | None:
        """The burst contributing most now (for attributing twitches to it), or None."""
        if not self.bursts:
            return None
        b = max(self.bursts, key=lambda b: b["amp"] * math.exp(-(now - b["start"]) / self.tau_s))
        return b["id"]
