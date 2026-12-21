# Column-average next-frame prediction for a small zero- or random-init image encoder (2026-12-20/21)

Part 1 of the small-model RL plan (`TODO_intrinsic_rl.md`, "Next PR"): can a small Qwen3.5-style vision
tower, built from zero or random init, train itself by predicting the next frame with column averages, and
do its merged tokens carry useful information for later parts of a model? Single runs on Bee's P40 (fp32,
up to 4 in parallel), one seed each unless noted. Data: Bee `~/results_data/column_encoder/` (one folder
per batch, named below; `*.jsonl` logs, `*.pt` checkpoints, `probe.json`). Code: `sili_quartz/vision/`,
`examples/video_column_pretrain.py`, `tools/probes/encoder_probe.py`; proofs in
`bend_proofs/column_input_prediction` and `bend_proofs/one_backward_energy`.

## Setup

- **Encoder** (`EncoderSpec`): 64 x 64 frames, 8 x 8 patches over 2 frames, width 192, 6 blocks, 3 heads,
  MLP 768, 2 x 2 merger to 192. Zero init (all weights 0, only energy breaks symmetry) or LeCun normal.
- **Columns**: chunks of 2 blocks averaged across depth; each group of 4 neurons predicts one value of the
  next frame at the token's own x, y (8 x 8 patch pooled to 4 x 4 x RGB); the merger is one more column
  (its 16 x 16 region). 4 neurons per value per layer, 8 per value per block column.
- **Energy**: ScanEnergy per spatial position across frames, no reference model (site mean = E|gelu(z)| =
  0.3989), self-set setpoints, dose 0.33.
- **Data**: UCF-101 split 1 at 10 fps, centre crop, 64 x 64 (`tools/data/ucf101_prep.py`; 9537 train /
  3783 test clips). Batch 16 clips of 6 frames, lr 3e-4, Adam.
- **Measures**:
  - *plain*: the column's next-frame error over copy's (copy = the current frame, below 1 beats copy),
    held-out clips;
  - *weighted*: the same with each token weighted by its change + 0.1 (the tokens that move);
  - *readout*: UCF101 action class (101 classes, chance 1%) by a linear softmax on the frozen encoder's
    merged tokens, 3000 train clips, 1500 test (`encoder_probe.py`); pixels pooled to 8 x 8 x 3 score
    11.5-11.7%;
  - *OSI > 0.3*: share of block-0 MLP neurons that are orientation selective on gratings.
  Readout is the deciding measure: the merged tokens are what later models get.

## 1. Energy against the task (moving squares, then UCF101)

Energy with the encoder blew up at first. Isolating energy's three gradients on synthetic moving squares
(random init, error at step 350, col0 / merger):

| energy gradients in the backward | grad norm @150 | error @350 |
|---|---|---|
| none | 0.49 | 1.15 / 0.92 |
| setpoint only | 0.59 | 1.40 / 1.01 |
| KL only | 0.50 | 1.43 / 0.89 |
| wake only | 12.4 | 6.5 / 14 |

The wake gradient was the culprit (applied per entry, not per token). Fixes: `wake_per_token` (divide by
the call's token count, as the setpoint error is) and `wake_resample` (a fresh random sign per fired entry),
both opt-in in `ScanEnergy`. Even then energy took 32-98% of Adam's second moment in the measured layers
(zero init 50-98%), at cosine near 0 or negative with the task. So energy's gradient moved out of Adam:
`--energy-sgd LR` runs the task's backward alone for Adam, then energy's alone, applied as plain SGD
(no second optimizer state).

20-minute UCF101 runs (`ucf_v1`, `ucf_esgd`, `ucf_esgd2`), readout:

| encoder | readout |
|---|---|
| pixels 8 x 8 x 3 | 11.5% |
| untrained random | 10.7% |
| random, no energy | 14.5% |
| random, energy in Adam | 12.4% |
| random, energy outside Adam (lr_e 3e-2 / 3e-3) | 14.3% / 14.3% |
| zero, energy in Adam | 7.5-7.9% |
| zero, energy outside Adam, lr_e 3e-1 / 3e-2 / 3e-3 / 1e-3 / 3e-4 | 8.0 / 8.9 / 9.3 (8.5 repeat) / 9.1 / 9.7% |

## 2. Two hours (`ucf_long`)

Same wall time, different step counts (energy outside Adam runs two backwards).

| arm | steps | plain (cols, merger) | weighted | readout | OSI > 0.3 |
|---|---|---|---|---|---|
| random, no energy | 19,500 | 1.43 / 1.45 / 1.45, 1.52 | .640 / .631 / .627, .719 | 14.3% | 9.8% |
| random, energy outside Adam 1e-3 | 6,500 | 1.75 / 1.89 / 1.99, 1.83 | .640 / .627 / .628, .747 | 14.1% | 4.2% |
| zero, energy in Adam | 8,000 | 2.08 / 2.07 / 2.23, 2.04 | .753 / .753 / .756, .882 | 8.4% | 0.8% |
| zero, energy outside Adam 1e-3 | 6,500 | 2.39 / 2.33 / 2.44, 2.02 | .724 / .716 / .714, .833 | 9.9% | 1.7% |

At the same step (4,500) the two random arms track each other on the columns (weighted .661 / .682 / .719
without energy, .660 / .671 / .700 with). No arm beat copy on plain error; all beat it on moving tokens.
Several arms show eval spikes at the same steps (shared training-batch order).

## 3. The input in the columns (`ucf_input`, `ucf_skip`)

Columns had to rebuild the current frame from scratch. Two ways to give it to them, 20 min each, compared
at the same step with the runs above:

- **member** (`input_member`): the current frame, pooled like the target, is one more member of every
  column's average ((block 1 + block 2 + input) / 3; merger (merger + input) / 2);
- **skip** (`input_skip`): prediction = copy + column average.

| arm (energy outside Adam unless noted) | readout without → with member | with skip |
|---|---|---|
| random, no energy | 14.5% → 14.4% | |
| random, lr_e 3e-3 | 14.3% → 15.2% | 12.0% |
| zero, lr_e 1e-3 | 9.1% → 10.6% | 6.9% |
| zero, energy in Adam | 7.5-7.9% → 7.1% | |

The member lowered the merger's error in every arm (random, energy outside Adam, step 1,000: weighted
.834 → .772). Skip predicted better (merger plain 1.28 against the member's 1.76, random, step 900) but
lowered the readout: its blocks only carry the change. Eight neurons per value (width 384): readout 15.9%
random / 9.3% zero at two thirds the steps; dropped.

## 4. Why no arm beat copy: the loss weight read the target (`ucf_floor`, `ucf_wfrom`)

Error split by how much each token changed (column 0, random, no energy, input member, 32,768 eval tokens):

| tokens | model error | copy error | model / copy | share of model's error |
|---|---|---|---|---|
| still half | 0.017 | 0.0001 | 140 | 29% |
| middle 40% | 0.028 | 0.008 | 3.6 | 37% |
| most-changed 10% | 0.104 | 0.134 | 0.77 | 35% |

The loss weighted each token by copy's error against the next frame + a floor of 0.1, so still tokens
carried a few percent of the loss. That weight reads the target, which moves the optimum of a weighted
squared loss (sum w y / sum w) toward "it changed" at every floor (`bend_proofs/column_input_prediction`
laws 12-15; laws 9-10's floor 1 had been an illustration, not an optimum). A weight from the input alone
(the change t - 1 -> t) keeps the mean. Random init, input member, energy outside Adam 3e-3, 20 min:

| loss weight | readout | still-half error | most-changed / copy | all tokens / copy |
|---|---|---|---|---|
| target, floor 0.1 | 15.2% | 0.034 | 0.87 | 2.79 |
| target, floor 1.0 | **16.5%** | 0.012 | 0.81 | 1.62 |
| input, floor 0.1 | 14.1% | 0.0075 | 0.78 | 1.28 |
| input, floor 1.0 | 13.8% | 0.0045 | 0.79 | 1.11 |
| uniform (plain squared error) | 13.0% | **0.0022** | 0.84 | **0.99** |

Zero init: target floor 0.1 10.6%, target floor 1.0 8.4%, input floor 0.1 9.1% readout (it learns in every
setting). Removing the bias fixes the still tokens and uniform ties copy, but the readout falls: the biased
weights, which push the encoder to represent change, gave the most useful tokens (a guess, not tested).

**Chosen default (user, 2026-12-21): uniform squared error + input member.** Uniform needs nothing but the
frames, so it works in every setup (the target's change is not available in all of them), and it is the
simplest. Target weighting, input weighting, skip and wider groups stay as opt-in flags, documented in
`column_encoder.py` with their readout gains and prediction costs, for when the readout has to be pushed.
Zero init has to work, and does, but settings are chosen on random init (sleep annealing will blur the two
later).

## 5. One backward for task + energy (`bend_proofs/one_backward_energy`, `timing`)

Keeping energy out of Adam ran two backwards. One ordinary backward cannot give the same step in any
framework: it carries one cotangent and returns only task + energy, while Adam on one part and SGD on the
other is not a function of the sum (laws 1-2; with SGD for both, one backward with the mixed cotangent would
do, law 3). One traversal carrying both cotangents as two channels gives the exact split (law 4),
`energy_scan.paired_backward` (ScanEnergy `record_injections` + autograd's batched gradients; a test checks
it against two backwards), at the same arithmetic as two backwards (law 5).

ms per step on the P40 (150 steps, one run at a time): no energy 107, energy in Adam 199, energy outside
Adam with two backwards 266, with the paired backward 283. Energy's own work is ~92 ms, the second backward
~68 ms; the paired backward is not faster in torch. Speeding up energy's step (its per-site small ops, a
fused two-channel backward) goes to sili's CUDA engine (TODO "Later, in sili: energy step speed").

## 6. Step time on the P40, and 4 clips per step (`ucf_batch`)

transformers' Qwen3.5 vision tower is slow on the P40 for two reasons: without flash attention it runs
attention once per image (480 calls a step at 16 clips x 5 windows x 6 blocks), and cuDNN's weight gradient
for the patch embedding's Conv3d (kernel = stride) took 10.6 ms a step (20% of the GPU time). Both have an
older-GPU version beside transformers' own (`ColumnEncoder(attention="one_call", patch_embed="linear")`,
the example's `--old-gpu auto`; same weights, a float64 test checks they match). ms per step, 16 clips x 6
frames:

| paths | no energy | energy outside Adam |
|---|---|---|
| transformers' | 105 | 274 |
| + one-call attention | 65 | 200 |
| + linear patch embedding | 50 | 172 |

The RTX 2060 is no faster (72 / 193 with one-call attention), the CPU is 6-10x slower (401 / 2,039), and a
batch is 0.5 ms over PCIe. At 50 ms the P40 is busy ~85% of the step and time grows with the batch (16 -> 64
clips: 62 -> 231 ms); a step has a fixed cost of ~12 ms (no energy) / ~36 ms (energy), so fewer clips per
step cost more per image (energy: 2.16 ms an image at 16 clips, 2.84 at 4, 7.7 at 1).

4 against 16 clips per step, 20 min each on the P40 together (random init, uniform + input member, energy
outside Adam 3e-3):

| | 16 clips | 4 clips |
|---|---|---|
| steps / clips trained on | 4,700 / 75,200 | 6,400 / 25,600 |
| readout | 13.9% | 14.8% |
| plain error / copy's at the end (block columns, merger) | .84 / .84 / .85, .86 | .84 / .85 / .86, .95 |
| all tokens / copy's (col 0); still half; most-changed 10% | 0.85; 0.00088; 0.77 | 0.86; 0.00105; 0.79 |
| OSI > 0.3 | 1.6% | 1.4% |

About the same (readout within single-run noise); 4 clips per step is the example's default since, closer
to real time in the prediction window. Uniform now beats copy on all tokens (0.85 against 0.99 in section
4) with more steps in the same time: at step 1,000 this 16-clip run matches the section-4 near-uniform run
(target weighting, floor 1000) to the third decimal (col 0: .9856 / .9858), and that run reached 1,100 steps
in its 20 min (four runs sharing the P40, before the older-GPU paths) against 4,700 here.

## 7. Single neurons are always on

The prediction window can show each value's 4 neurons as separate images. They look always on, averaging
to the right thing. Batch-4 checkpoint, 16 held-out clips:

| block column | input member's share of a neuron (median) | blocks' own part, mean abs | a group's 4 neurons, mean pairwise correlation (lowest) |
|---|---|---|---|
| 0 | 0.20 | 1.36 | -0.21 (-0.27) |
| 1 | 0.13 | 2.44 | -0.30 (-0.40) |
| 2 | 0.16 | 2.45 | -0.30 (-0.50) |

(The current frame, pooled: mean abs 0.51.) Entries below 0.1 x the layer's mean abs: block outputs (the
residual stream the columns average) 6.7% (block 0) to 12.1% (block 5), MLP hidden units (what energy gates)
5.9% to 9.3%. The column loss only constrains a group's mean, the residual stream has no gate, energy's KL
density sits at 0.8 without a reference model, and GELU is nonzero below 0. Levers for later (TODO "sparser
column neurons"): a lower KL density; columns from the MLP hidden units.

## Open

- Readout is single runs; 1-2 points between settings is within plausible noise.
- No arm in this document ran with the chosen default (uniform + member) for more than 20 minutes.
- 4 vs 16 clips per step: one run each, run together; not repeated or run alone.
- The simultaneous eval spikes (shared batch order) were not investigated.
- EnergyWrapper does not have `wake_per_token`, `wake_resample` or `record_injections` yet.
