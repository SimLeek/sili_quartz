"""Output energy as twitches: the energy of sili_quartz.energy.energy_scan on the actor's key and button
columns, stepped once per decision, in seconds.

Why (user, 2026-12-11): the combination round sat in a menu for 91 minutes with a near-deterministic
policy; nothing on the output side ever acted without being chosen. Infants in active sleep twitch, and
the feedback from those twitches trains the body map.

The key columns are one energy site (a `ScanSite` over `nn.Identity`, as `make_energy`'s output site), one
neuron per key, its activity the share of the decision's key slots holding that key. Each decision steps it
once through `ScanEnergy.apply`, so `energy_scan`'s dynamics, thresholds and dose apply unchanged:

    c = e (1 - decay) + drive + noise,   e <- c - cost * use

- e >= 2: **fire**, the next decision presses the key once (one sub-step, about a 0.5 s twitch), e = 0;
- e <= -2: **shut off**, the next decision cannot press it (a brief release); e is held at -2 and recharges
  (below 0 at the base drive, gated or not; only the charge above 0 toward a twitch is gated).

The site's dose (`ScanEnergy._dose_values`: cost = site cost, drive = cost * mean * drive_mult, decay =
drive / decay_div, noise) is per second here and multiplied by each decision's dt (noise by sqrt(dt)). The
rates come from targets, not tuning:

- drive = 2 R / (60 n): the n keys together twitch R times a minute (human infants in active sleep, about
  5-25 per minute over the whole body, mostly 7-15: Sokoloff et al. 2020, Dev. Psychobiol. 62:697);
- cost = drive + 2 / H: a key held without a break lasts about H seconds before its first release.
  Minecraft resets a block's mining progress on release, so H must exceed the time to break what the
  agent mines first: a log by hand, 3 s; H = 6 s. The site's mean is drive / cost, the share of time a key
  can be held indefinitely.

The site has its own ScanEnergy at dose 1: the actor runs the model's energy at dose 0 (the learner trains
with it), and twitching needs a nonzero dose on the output side. Gating (trapped, frustration bursts, LC)
sets the site's drive_mult, energy's own drive knob; held keys tire whatever the gate.

A twitched token is logged with the model's own log-probability (not the forced 1), so the learner credits
it as the agent's own action, as reafference would. About R tokens a minute; a small, stated bias.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from sili_quartz.energy.energy_scan import ScanEnergy, ScanSite


def twitch_rates(rate_per_min: float, n_cols: int, hold_s: float) -> tuple[float, float]:
    """(drive, cost) per second for n_cols columns twitching rate_per_min times a minute together, and a
    held column releasing first after hold_s seconds."""
    assert rate_per_min > 0 and n_cols > 0 and hold_s > 0
    drive = 2.0 * rate_per_min / (60.0 * n_cols)
    return drive, drive + 2.0 / hold_s


def twitch_site(rate_per_min: float, n_cols: int, hold_s: float) -> ScanSite:
    """The key columns' energy site, its dose per second: _dose_values gives cost = cost/s and
    drive = cost * mean = drive/s."""
    drive, cost = twitch_rates(rate_per_min, n_cols, hold_s)
    return ScanSite(nn.Identity(), mean=drive / cost, scale=1.0, cost=cost)


class Twitch:
    """cols: one entry per key column, the indices (into the sampler's logits) of that key's single-token
    forms (a key name can be several vocabulary tokens, e.g. with and without a leading space). The
    sampler calls `adjust(logits)` at every position (after the grammar mask) and `took(idx)` with what it
    sampled; the actor calls `end_decision(used, dt)` after each decision, used keyed by column number.
    A column with no tokens (a mouse direction) is never forced or masked here: the caller applies its
    fires (takes it out of `pending`, adds it to `forced`).
    The energy is `self.energy` (a ScanEnergy, site 0); `levels()` reads it."""

    def __init__(self, cols: list[list[int]], rate_per_min: float, hold_s: float, seed: int = 0,
                 decay_div: float = 40.0):
        self.cols = [list(c) for c in cols]
        self.col_of = {i: k for k, c in enumerate(self.cols) for i in c}
        self.site = twitch_site(rate_per_min, len(self.cols), hold_s)
        self.energy = ScanEnergy([self.site], decay_div=decay_div)
        self.drive, self.cost = twitch_rates(rate_per_min, len(self.cols), hold_s)  # per second, for the log
        # start spread over [0, 2): columns fire at staggered times, not all at once after the first interval
        g = torch.Generator().manual_seed(seed)
        self.energy.load_states([torch.rand(len(self.cols), generator=g) * 2.0], "cpu")
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.pending: set[int] = set()   # fired columns: press once in this decision
        self.blocked: set[int] = set()   # shut-off columns: not pressed in this decision
        self.forced: list[int] = []      # columns this decision's twitches pressed (for the log)

    def levels(self) -> list[float]:
        return self.energy.states[0].tolist()

    def adjust(self, logits: torch.Tensor) -> tuple[torch.Tensor, int | None]:
        """(logits with shut-off columns' tokens masked, a fired column's token to take here or None). A
        fired column is taken at the first position where the grammar allows one of its tokens; masking
        never removes every option."""
        blocked_idx = [i for k in self.blocked for i in self.cols[k]]  # columns without tokens block nothing
        if blocked_idx:
            idx = torch.tensor(blocked_idx, device=logits.device)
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
        """used: column -> share of the decision's key slots holding it. Steps the site once over dt seconds;
        returns (columns that fire next decision, columns shut off for it). charge False: drive_mult 0 this
        decision (twitching gated off); scale: drive_mult otherwise (a frustration burst's level, the LC
        tonic scale). Use still tires held keys either way, and a tired column (energy below 0) recharges at
        the base drive whatever the gate: the gate scales only the charge toward a twitch. (Gating every
        column's drive left a tired column at the shut-off threshold for good while not frustrated, blocked
        on about half the decisions by the noise: 4-5 of 17 Craftax actions per decision, 2026-12-22.)"""
        gate = max(0.0, scale) if charge else 0.0
        self.site.drive_mult = 1.0
        drive, cost, decay, expl = self.energy._dose_values(self.site)
        self.site.drive_mult = gate
        n = len(self.cols)
        e0 = self.energy.states[0]
        tired_now = (e0 < 0).float() if e0 is not None else torch.zeros(n)
        mult = tired_now + (1.0 - tired_now) * gate  # per column: the base drive while recharging, else gated
        self.energy.doses[0] = torch.stack([drive * dt * mult, torch.full((n,), cost * dt), decay * dt * mult,
                                            torch.full((n,), expl * math.sqrt(max(dt, 0.0)))])
        x = torch.zeros(1, 1, len(self.cols))
        for k, u in used.items():
            x[0, 0, k] = float(u)
        state = torch.get_rng_state()
        torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=self.gen)))  # apply's noise
        try:
            out = self.energy.apply(0, x)[0, 0]
        finally:
            torch.set_rng_state(state)
        e = self.energy.states[0]
        fire = [k for k in range(len(self.cols)) if float(out[k]) == 2.0 and float(e[k]) == 0.0]
        tired = [k for k in range(len(self.cols)) if float(e[k]) <= -2.0]
        self.pending, self.blocked, self.forced = set(fire), set(tired), []
        return fire, tired


class FrustrationBursts:
    """Twitch drive from frustration, as extinction bursts (numbers from the literature,
    docs/results/2026-12-13-frustration-twitch.md); the level is the twitch site's drive_mult:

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
