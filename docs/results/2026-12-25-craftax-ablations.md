# Craftax-Classic ablation matrix (PR 2)

16 arms x seeds 0, 1, 2, 1M steps each (16 worlds x 62,500 steps), persistent worlds (respawn instead
of episode end, hostiles cleared on respawn). Submitted by `tools/craftax_ablations.py`, packed onto
Bee's P40 and 2060 by `tools/run_queue.py`. No run ever trains on the game's reward and none is
pretrained. A seed sets the worlds and the initial weights alike, so arms with the same seed play the
same worlds. Data: Bee `~/results_data/craftax/abl/` (per-arm summary `summary.json`); four seed-0
runs come from the v2 batch with identical settings (`v2_agent_random`, `v2_ctec`, `v2_rnd`,
`v2_random` (uniform policy)).

Our agent arms (`examples/craftax_agent.py`) each change one thing from the full agent (LeCun init,
reward drives energy + episodic + progress + noop_dev, health dual, decoder energy, Twitch).
Controls (`examples/craftax_ctec.py`): C-TeC as published (separate 29.5M contrastive critic),
C-TeC with its critic as heads on its own GRU ("columns"), frozen-target novelty (RND), the uniform policy
(every action equally likely).

The leak fixed in bc9d894 (a reference cycle kept each forward's graph alive) changed memory only,
not computation; v2_agent_random and ABL_no_noop_dev_s0 ran on the leaky code, the rest on the fix.
The first zero-init seed 0 (v2_agent_zero) died of it at 69%; full_zero s0 here is its rerun.

## Mean ± sd over 3 seeds (each seed: mean over 16 worlds)

| arm | what changes | seen | walked | actions | ach. ever | ach. per life | deaths/world | entropy, last 25% |
|---|---|---|---|---|---|---|---|---|
| full_lecun | full agent, LeCun init | 16.9 ± 3.1 | 10.1 ± 2.2 | 68.4 ± 6.5 | 54.2 ± 11.7 | 5.1 ± 4.5 | 353 ± 43 | 0.086 ± 0.130 |
| full_zero | full agent, zero init | 37.8 ± 6.2 | 38.1 ± 4.5 | 78.8 ± 1.8 | 74.5 ± 1.1 | 7.6 ± 2.9 | 464 ± 13 | 1.040 ± 0.882 |
| no_energy_drive | without the energy reward | 29.7 ± 9.3 | 22.2 ± 7.1 | 73.8 ± 3.1 | 66.4 ± 6.8 | 9.4 ± 0.2 | 438 ± 32 | 2.168 ± 0.928 |
| no_episodic | without episodic novelty | 16.3 ± 4.3 | 9.0 ± 3.0 | 62.5 ± 3.7 | 44.0 ± 5.8 | 2.8 ± 2.4 | 347 ± 45 | 0.000 ± 0.000 |
| no_progress | without learning progress | 16.8 ± 5.9 | 9.1 ± 3.7 | 61.2 ± 6.2 | 45.3 ± 8.2 | 4.4 ± 1.4 | 378 ± 42 | 0.000 ± 0.000 |
| no_noop_dev | without noop deviation | 16.3 ± 11.2 | 12.3 ± 12.7 | 64.2 ± 10.6 | 50.2 ± 17.5 | 5.7 ± 0.7 | 381 ± 119 | 0.004 ± 0.006 |
| no_health | health dual off | 18.4 ± 11.6 | 15.3 ± 12.3 | 68.5 ± 8.5 | 57.5 ± 14.6 | 9.5 ± 3.8 | 412 ± 69 | 0.000 ± 0.000 |
| no_decoder_energy | decoder energy mechanism off | 15.4 ± 6.7 | 9.0 ± 4.7 | 64.1 ± 6.1 | 50.0 ± 8.4 | 6.8 ± 1.4 | 332 ± 47 | 0.338 ± 0.585 |
| no_twitch | Twitch off | 8.5 ± 4.5 | 3.0 ± 1.9 | 49.1 ± 8.1 | 25.2 ± 11.7 | 1.8 ± 2.5 | 297 ± 55 | 0.001 ± 0.001 |
| ctec_drive_lecun | C-TeC reward replaces energy reward | 23.3 ± 10.7 | 14.9 ± 9.0 | 67.7 ± 11.9 | 55.3 ± 19.7 | 4.5 ± 2.6 | 381 ± 46 | 0.240 ± 0.142 |
| ctec_drive_zero | same, zero init | 27.7 ± 7.2 | 24.6 ± 8.7 | 75.3 ± 3.5 | 70.0 ± 5.7 | 6.1 ± 1.8 | 433 ± 70 | 0.612 ± 0.579 |
| ctec_drive_no_energy | same, energy mechanism + health off | 11.2 ± 5.6 | 5.0 ± 3.5 | 52.1 ± 7.6 | 30.3 ± 9.7 | 1.6 ± 0.6 | 323 ± 41 | 0.252 ± 0.056 |
| ctec | control: C-TeC as published | 57.3 ± 4.2 | 56.7 ± 8.5 | 76.0 ± 6.2 | 67.3 ± 9.4 | 2.5 ± 0.9 | 459 ± 3 | 1.311 ± 0.097 |
| ctec_columns | control: C-TeC critic on its own GRU | 69.6 ± 7.1 | 77.8 ± 3.6 | 89.8 ± 2.0 | 87.9 ± 1.9 | 10.6 ± 0.4 | 451 ± 6 | 1.312 ± 0.239 |
| frozen_target | control: frozen-target novelty (RND: a predictor learns to match a frozen randomly initialized network; its error is the novelty) | 62.0 ± 4.4 | 61.0 ± 2.9 | 85.8 ± 1.0 | 83.5 ± 1.2 | 10.9 ± 1.0 | 432 ± 11 | 1.796 ± 0.025 |
| uniform_policy | control: uniform policy (every action equally likely) | 13.1 ± 0.2 | 9.3 ± 0.4 | 70.1 ± 1.5 | 62.5 ± 2.3 | 11.6 ± 0.1 | 393 ± 11 | (uniform, 2.833) |

Percentages: seen = map cells ever in view; walked = reachable cells stood on; actions = the 16
non-noop actions ever performed; ach. ever = the 22 achievements ever earned in the world; ach. per
life = mean achievements per life / 22 (comparable to published "reward %"). Entropy: policy entropy
in nats averaged over the last quarter of the run (uniform over 17 actions = 2.833).

## Per seed (seen / ach. ever / ach. per life, %; final entropy)

| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| full_lecun | 20.3 / 67.3 / 10.3; 0.000 | 14.4 / 50.3 / 2.4; 0.604 | 16.1 / 44.9 / 2.5; 0.000 |
| full_zero | 40.8 / 75.3 / 4.4; 0.054 | 30.7 / 73.3 / 8.2; 1.150 | 42.0 / 75.0 / 10.1; 1.328 |
| no_energy_drive | 28.1 / 69.6 / 9.3; 2.660 | 21.3 / 58.5 / 9.6; 2.706 | 39.7 / 71.0 / 9.4; 0.000 |
| no_episodic | 19.9 / 38.4 / 1.1; 0.000 | 11.5 / 43.8 / 1.8; 0.000 | 17.4 / 50.0 / 5.5; 0.000 |
| no_progress | 22.2 / 50.9 / 5.6; 0.000 | 17.7 / 49.1 / 4.6; 0.000 | 10.5 / 35.8 / 2.9; 0.000 |
| no_noop_dev | 13.8 / 49.1 / 5.5; 0.000 | 28.5 / 68.2 / 6.5; 0.000 | 6.6 / 33.2 / 5.2; 0.005 |
| no_health | 31.5 / 73.3 / 13.8; 0.000 | 14.3 / 54.5 / 7.1; 0.000 | 9.3 / 44.6 / 7.5; 0.000 |
| no_decoder_energy | 19.6 / 49.1 / 5.2; 1.316 | 19.0 / 58.8 / 7.1; 0.000 | 7.6 / 42.0 / 7.9; 0.012 |
| no_twitch | 12.0 / 34.1 / 4.7; 0.001 | 10.1 / 29.5 / 0.3; 0.001 | 3.4 / 11.9 / 0.3; 0.000 |
| ctec_drive_lecun | 24.1 / 63.1 / 6.8; 0.005 | 33.6 / 69.9 / 5.1; 0.599 | 12.2 / 33.0 / 1.7; 0.004 |
| ctec_drive_zero | 35.5 / 75.6 / 4.7; 0.000 | 21.4 / 64.2 / 8.2; 1.322 | 26.2 / 70.2 / 5.5; 0.001 |
| ctec_drive_no_energy | 12.5 / 34.1 / 1.5; 0.059 | 16.0 / 37.5 / 1.1; 0.001 | 5.1 / 19.3 / 2.3; 0.003 |
| ctec | 61.4 / 76.1 / 3.2; 1.241 | 57.5 / 68.5 / 2.8; 1.193 | 53.1 / 57.4 / 1.5; 1.260 |
| ctec_columns | 74.4 / 86.4 / 10.5; 1.044 | 61.5 / 87.2 / 10.3; 1.561 | 73.0 / 90.1 / 11.0; 0.738 |
| frozen_target | 64.4 / 84.4 / 10.9; 1.630 | 56.9 / 82.1 / 9.9; 1.627 | 64.6 / 84.1 / 11.9; 1.721 |
| uniform_policy | 13.1 / 64.2 / 11.5 | 12.9 / 59.9 / 11.7 | 13.2 / 63.4 / 11.6 |

## Observations (no verdict)

- Most of our agent runs end with policy entropy near 0 (one action). Only full_zero and
  no_energy_drive end with entropy above 1 in two of three seeds; ctec_drive_zero, ctec_drive_lecun,
  full_lecun and no_decoder_energy in at most one.
- Every arm of our agent is below the uniform policy on achievements per life (best: no_health 9.5,
  no_energy_drive 9.4, uniform policy 11.6). On map seen and walked, full_zero (37.8 / 38.1), no_energy_drive,
  ctec_drive_zero, ctec_drive_lecun and no_health are above the uniform policy (13.1 / 9.3); no_twitch and
  ctec_drive_no_energy are below it.
- Zero init is above LeCun init on every coverage measure, both with the energy reward (full_zero
  vs full_lecun) and with C-TeC's (ctec_drive_zero vs ctec_drive_lecun).
- Removing Twitch gives the lowest coverage of any arm.
- Controls: Frozen-target novelty and C-TeC-on-its-own-GRU reach 62-70% seen and 84-88% achievements ever; C-TeC as
  published sees 57% of the map but earns the fewest achievements per life of the controls (2.5%).
- Several arms have sd comparable to the gap between them (no_noop_dev, no_health, ctec_drive_lecun);
  3 seeds do not separate those.
