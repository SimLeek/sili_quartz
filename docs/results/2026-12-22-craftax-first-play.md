# Craftax-Classic first play (PR 2, run v1)

Two agents, 2 hours each, side by side on the P40 (`examples/craftax_agent.py`, commit 15ee6cf).
Both use the PR 1 input defaults (column encoder with block + predictive energy, JEPA+VICReg
merger) and the Minecraft-branch actor defaults (energy / episodic / progress / noop-deviation
reward mix, warm critic, PPO, two-sided participation-ratio dual, frustration bursts, Twitch).
16 worlds each, 32-decision segments, sapling digging on, respawn clears hostile mobs.
The only difference: the decoder's initial weights (random vs zero).
Data: Bee `~/results_data/craftax/v1_{random,zero}`.

## Final coverage (mean over 16 worlds, 55,800 steps per world)

| | random init | zero init |
|---|---|---|
| levels reached (of 1) | 1.0 | 1.0 |
| map seen | 20.4% | 13.3% |
| reachable cells walked | 10.4% | 9.1% |
| actions performed (of 16) | 68.4% | 72.3% |
| achievements (of 22) | 60.5% | 64.8% |
| deaths per world | 320 | 377 |

## Over time

| min | random: entropy | random: top actions | random: blocked / 512 | random: seen | random: ach | zero: entropy | zero: seen | zero: ach |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.41 | place furnace, place stone, do | 0 | 2.1% | 2.8% | 2.833 | 2.3% | 1.4% |
| 11 | 0.00 | place furnace, make iron sword, place table | 259 | 17.1% | 49.4% | 2.833 | 8.1% | 50.0% |
| 31 | 0.00 | place furnace, do, make iron sword | 256 | 17.4% | 54.5% | 2.833 | 10.0% | 59.4% |
| 62 | 2.15 | noop, place stone, make stone sword | 372 | 20.2% | 59.4% | 2.832 | 11.6% | 61.6% |
| 83 | 0.00 | place stone, sleep, make iron sword | 314 | 20.3% | 60.2% | 2.831 | 12.3% | 62.8% |
| 120 | 0.00 | place stone, sleep, make stone sword | 490 | 20.4% | 60.5% | 2.830 | 13.3% | 64.8% |

Entropy of a uniform policy over 17 actions is 2.833. "Blocked" counts decisions where Twitch
had tired the chosen action (out of 16 worlds x 32 decisions per segment).

## Observations (no verdict)

- Random init: the policy collapsed to one action within 11 minutes, mostly actions that do
  nothing in place (place furnace/stone without materials, sleep). Only 2-15% of steps change the
  world; Twitch blocks most decisions because the same action is chosen over and over. Map seen
  stops growing at about 62 minutes.
- Zero init: the policy never moved off uniform (entropy 2.833 to 2.830). The middle layer's
  participation ratio is undefined (all activations 0), the dual stays at 0, and decoder gradient
  norm is 0.04 against 5.9 for random init. It behaves as a random agent.
- Neither agent left level 1 (Classic has one level). The zero-init (random-behaving) agent
  unlocked more achievements; the collapsed agent saw more of the map, mostly from the early
  minutes and one burst of entropy near minute 62.
- The noop-deviation reward is two to three orders of magnitude larger than the other drives
  before mixing (231 vs 0.2 episodic at the end of the random-init run).
