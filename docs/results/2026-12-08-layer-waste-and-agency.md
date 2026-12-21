# Dead / duplicate neurons in GameScaling, and the agency probe (2026-12-08)

Two probes on Bee (P40), both on frames from Minecraft runs.

## 1. Dead and duplicate neurons (tools/probes/layer_diversity_probe.py)

Question (user): energy/KL recovered about 12 % effective width in the high-lr toy
(2026-12-08-capacity.md). Does the real model carry that kind of waste?

Read: the 3,584 `mlp.act_fn` outputs per block, 1,920 rows (240 frames x 8 patch rows), frames
from t_B1c for every checkpoint. dead = a neuron's peak below 1 % of the 90th-percentile
neuron's peak. duplicate = pair correlation > 0.9 of the MLP output (the 1,024-wide hidden
size, over 240 frame means), not of the energy neurons. Both are superseded by section 1b. Effective width = participation
ratio of the neuron covariance.

| checkpoint | eff width, mean of 24 | min (layer) | max (layer) | layer 22 / 23 | dead share, max over layers | duplicate share, max |
|---|---|---|---|---|---|---|
| base GameScaling | 38.5 | 18.1 (23) | 50.0 (4) | 23.1 / 18.1 | 0 | 0.0033 |
| B1c (reactivity 1e-5) | 69.4 | 31.0 (0) | 123.8 (18) | 78.2 / 57.7 | 0 | 0.0009 |
| A8 (setpoint error 0.01) | 49.7 | 5.0 (23) | 80.5 (3) | 17.4 / 5.0 | 0 | 0.0036 |
| A8b (setpoint error 1e-4) | 76.9 | 8.9 (23) | 108.2 (13) | 91.7 / 8.9 | 0 | 0.0006 |
| A8c (setpoint error 1e-3) | 50.7 | 4.4 (23) | 87.2 (6) | 21.6 / 4.4 | 0 | 0.0129 |

Per-layer effective width:

```
base [27 47 33 44 50 44 37 45 46 42 40 47 43 37 36 37 34 38 45 41 34 33 23 18]
B1c  [31 56 34 64 54 43 49 52 62 60 61 69 72 67 73 86 90 105 124 97 89 92 78 58]
A8   [33 55 68 80 79 67 64 67 69 58 62 60 57 46 51 40 52 53 42 29 21 16 17 5]
A8b  [35 57 54 71 76 81 72 82 79 78 86 88 104 108 107 89 82 89 90 80 66 70 92 9]
A8c  [35 57 78 86 75 60 87 59 74 78 65 44 39 36 33 31 45 57 83 30 23 18 22 4]
```

Reading:
- No hard-dead neurons anywhere, and duplicates stay at or under 1.3 %. The waste the toy showed
  (28 % dead at lr 3e-2 with ReLU) does not appear in the pretrained model at these thresholds.
  SiLU is never exactly zero, so this counts only hard-dead units; rarely-used units are not
  measured.
- The base model's activity is concentrated (~38 directions of 3,584). Known outlier activation
  dimensions dominate a participation ratio, so this is probably not waste.
- Every trained run widened the early and middle layers. The setpoint-error runs (A8, A8b, A8c)
  narrowed the last block to 4-9, below base's 18. B1c (the scan energy at reactivity 1e-5) is
  the only run that widened the last block too (58).

## 1b. Better measures, and what keeps the last layer open (probe v3, 5e9ce2b)

Why the first table read 0 dead: a SiLU unit whose gate sits near -1 to -3 never opens but still
outputs |h| of 0.15-0.28 on every patch, above the threshold. The dormant ratio of Sokar et al.
2023 misses it too (tests/test_layer_diversity_probe.py builds the case). v3 adds: the share of
neurons open (output > 0) on under 1 % of the 52,800 patches ("rarely on"); never on; Sokar's
dormant ratio; near duplicates among the 3,584 energy neurons themselves (|corr| > 0.9 over the
1,920 sampled patches, share of neurons with a partner); and the effective width of the
correlation matrix ("std width": each neuron scaled to unit variance, so outlier neurons cannot
dominate).

Runs, chosen to separate the four ways B1c differs from the A8 runs:

| run | policy gradient | lr (LoRA) | setpoint error (reactivity) | data |
|---|---|---|---|---|
| B1c | on | 5e-5 | 1e-5 | live, 2 h |
| R5 | on | 5e-5 | off | live |
| A7 | off | 1e-3 | off | replay, 1 h |
| A8b / A8c / A8 | off | 1e-3 | 1e-4 / 1e-3 / 1e-2 | replay, 1 h |
| A10 | off | 5e-5 | 1e-4 | replay, 4 h |

Std width per layer:

```
base  [32 54 39 75 75 66 54 59 58 53 48 57 54 50 49 63 65 83 96 81 71 68 63 67]
B1c   [35 60 36 73 71 59 59 62 72 69 69 79 85 81 85 111 130 170 210 155 137 144 146 124]
R5    [34 60 85 73 56 49 48 47 51 55 53 60 64 61 59 80 81 98 107 84 68 68 65 68]
A7    [39 53 35 85 9 13 16 19 12 15 13 15 21 24 22 19 24 28 35 40 40 40 30 19]
A8b   [40 63 70 85 92 89 73 81 75 80 84 90 106 108 96 82 77 83 91 74 54 56 48 8]
A8c   [39 64 104 96 79 58 85 55 71 76 64 47 42 38 34 33 47 58 87 38 27 25 24 4]
A8    [38 63 88 92 89 65 67 63 69 59 60 57 50 42 44 33 52 47 36 26 20 19 20 5]
A10   [35 64 79 91 80 80 71 83 94 87 79 84 82 73 68 73 69 66 89 65 41 35 45 48]
```

Rarely on (open on < 1 % of patches), % of neurons per layer:

```
base  [0.6 0.3 2.3 10.4 7.9 6.2 6.1 9.8 7.2 4.5 4.5 7.1 5.6 6.3 7.0 10.5 11.3 13.8 16.6 16.2 14.0 18.7 26.6 34.3]
B1c   [1.3 0.7 4.7 9.1 19.7 10.1 5.7 9.0 5.9 2.9 2.6 4.0 3.3 3.4 3.3 4.4 6.6 9.2 12.2 20.1 20.2 25.0 25.9 14.6]
R5    [3.7 8.0 66.3 66.2 32.4 23.7 17.9 14.7 9.9 5.3 4.9 7.7 6.8 7.5 6.8 10.8 11.4 16.2 20.1 21.1 19.6 23.4 31.4 36.9]
A7    [2.1 6.9 78.3 70.3 48.0 52.0 44.5 39.6 16.3 11.4 5.9 3.5 4.8 6.6 6.8 9.9 12.0 13.9 17.7 18.8 16.1 17.5 29.3 46.3]
A8b   [0.5 0.1 5.1 5.4 2.6 1.8 0.6 2.2 1.7 1.4 0.7 0.3 0.3 0.1 1.3 2.9 1.1 2.8 5.8 19.9 17.2 31.7 59.0 97.0]
A8c   [0.3 0.2 2.6 2.4 1.5 0.7 0.3 0.3 0.1 0.4 0.4 1.3 1.3 1.4 1.0 2.2 0.2 0.7 0.9 1.8 0.6 3.3 14.1 89.7]
A8    [0.4 0.1 0.8 0.4 0.6 1.0 0.7 1.4 1.7 1.8 1.2 1.4 0.8 0.4 0.3 0.5 0.1 0.1 0.2 0.4 0.1 0.9 12.5 60.2]
A10   [1.5 0.6 10.7 6.1 3.2 2.0 1.5 3.3 2.6 2.3 2.4 2.2 1.1 1.1 1.0 1.1 0.8 0.9 1.2 1.7 1.3 2.5 11.9 43.9]
```

| run | never on, max layer | Sokar dormant (tau 0.025 / 0.1), max | energy neurons with a duplicate: last layer / mean | duplicate pairs, max |
|---|---|---|---|---|
| base | 3.3 % | 0 / 0.03 % | 1.4 % / 0.15 % | 5.5e-5 |
| B1c | 0.95 % | 0 / 0 | 0.8 % / 0.11 % | 4.5e-5 |
| R5 | 14.1 % | 0 / 0 | 1.4 % / 0.16 % | 6.0e-5 |
| A7 | 14.5 % | 0 / 0 | 3.3 % / 0.53 % | 1.3e-4 |
| A8b | 0.31 % | 0 / 0 | 7.9 % / 0.38 % | 1.8e-4 |
| A8c | 0.06 % | 0 / 0 | 5.4 % / 0.31 % | 1.2e-4 |
| A8 | 0.06 % | 0 / 0 | 2.5 % / 0.17 % | 6.2e-5 |
| A10 | 0.19 % | 0 / 0 | 1.0 % / 0.20 % | 1.3e-4 |

Reading (one seed per arm; A10 ran 1,145 steps against 201-462 for the others):
- Sokar's dormant ratio reads 0 everywhere; on SiLU only the open-frequency sees silent units.
- Base's narrow last layer in the raw width (18) was outlier neurons: its std width is 67. A third
  of base's last-layer neurons are rarely on (34 %).
- Without the setpoint, layers 3-8 close: R5 (live, policy on) 66 % rarely on at layers 3-4,
  A7 (replay) 78 %, and up to 14 % never on. Every run with the setpoint keeps those layers
  under ~20 %. This is the setpoint's job (boosting never-firing neurons) showing up in the
  real model.
- Last layer, with policy gradient: B1c (setpoint 1e-5) std width 124 and 15 % rarely on;
  R5 (no setpoint) 68 and 37 %, about base. The small setpoint is what opened it.
- Last layer, without policy gradient: it closes even with no setpoint (A7: 19, 46 % rarely on).
  The setpoint at high lr closes it further (A8b 8 / 97 %, A8c 4 / 90 %, A8 5 / 60 %); the same
  setpoint at 20x lower lr leaves it at 48 / 44 % (A10). The closed last layer is where the
  duplicates collect (A8b: 7.9 % of its neurons have a partner).
- Energy-neuron duplicates are rare in every run (pair share <= 1.8e-4); layers 15-16 carry ~1-2 %
  in all runs, base included.

## 2. Agency and self vs other (tools/probes/agency_probe.py)

Pairs: 60 per class (camera, walk, act, still, world) from t_B1c, t_B1c_n2, t_U1, t_R2,
t_R2_n2, t_W1. Each pair is read as the actor reads it (frame n, action n as text, frame n+1).
Checkpoints: base, B1c step 462, U1 step 474. Best block per contrast; "mean" = mean over the
last image's patches, "last" = last token.

Agency from states (acc = leave-one-out accuracy; acc_swap = refit after the action text is
swapped, so pixels only; reliance = share of the class gap the action text moves, 0 = ignored,
1 = text decides):

| checkpoint | read | act-world acc / swap / reliance | camera-world | walk-world | act-still |
|---|---|---|---|---|---|
| base | mean | 0.858 / 0.825 / 0.30 | 0.775 / 0.800 / 0.11 | 0.842 / 0.842 / 0.05 | 0.800 / 0.792 / 0.29 |
| B1c | mean | 0.833 / 0.842 / 0.32 | 0.792 / 0.825 / 0.13 | 0.842 / 0.842 / 0.05 | 0.792 / 0.750 / 0.37 |
| U1 | mean | 0.808 / 0.825 / 0.25 | 0.758 / 0.733 / 0.05 | 0.825 / 0.842 / 0.10 | 0.733 / 0.783 / 0.28 |
| base | last | 0.975 / 0.975 / 0.80 | 0.958 / 0.925 / 0.66 | 0.933 / 1.000 / 0.57 | 1.000 / 1.000 / 0.82 |
| B1c | last | 0.992 / 0.975 / 0.73 | 0.933 / 0.983 / 0.55 | 0.958 / 0.958 / 0.36 | 0.992 / 0.992 / 0.86 |
| U1 | last | 0.975 / 0.958 / 0.64 | 0.875 / 0.917 / 0.49 | 0.858 / 0.858 / 0.28 | 0.908 / 0.875 / 0.60 |

Text concepts (concepts/self.json) projected on the frame contrasts: the largest random-split
null percentile over the 24 blocks, with its d:

| checkpoint | read | agency act-world | self-other act-world | self-other camera-world |
|---|---|---|---|---|
| base | mean | 0.990, d -1.06 | 0.970, d -1.43 | 0.945, d -1.07 |
| B1c | mean | 0.935, d -1.09 | 0.995, d -1.61 | 1.000, d -1.21 |
| U1 | mean | 0.960, d -0.90 | 0.950, d -1.01 | 0.985, d -1.08 |
| base | last | 0.890, d -1.18 | 1.000, d -2.04 | 0.975, d -1.09 |
| B1c | last | 0.975, d -1.94 | 0.950, d -1.73 | 0.865, d -1.13 |
| U1 | last | 0.980, d +1.12 | 0.975, d +1.52 | 0.855, d +0.69 |

All rows (every block, both reads, self-neutral and other-neutral too) are in the data file.

Reading:
- The classes separate from pixels alone (acc_swap 0.73-1.0), as they must: they were defined
  by where the pixels change. So accuracy does not measure agency; reliance does.
- Reliance on its own action text is moderate in the patch read (0.05-0.37) and high in the last
  token (0.28-0.86). It is already there in base and does not rise with training. U1 is lower
  than base on every contrast. This matches the registered prediction only in part: agency is
  not weak on base, and nothing in these runs trained action-aware prediction (10b), so the
  "stronger after 10b" half is untested.
- The text concepts are at the noise level. The table takes the maximum over 24 blocks, so a
  percentile of 0.95-1.0 is expected under the null. The signs also flip between checkpoints:
  in the last-token read, act frames lean toward "it happened" and "someone else" on base and
  B1c but toward "I did it" and "I" on U1. And other-neutral is as strong as self-neutral (data
  file), so whatever the frames move along is not specific to the self. Consistent with the
  prediction: self vs other near the null.

Data (not in the repo, on Bee under `~/results_data/`): `2026-12-08-layer-waste-layer_div2.jsonl`, `2026-12-08-layer-waste-layer_div3.jsonl`, `2026-12-08-agency.jsonl`.
