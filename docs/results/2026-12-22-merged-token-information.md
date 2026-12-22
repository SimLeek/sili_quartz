# What the column encoder's merged tokens keep, without a task (2026-12-22)

Readout (UCF-101 class from mean-pooled merged tokens) picks one task. This asks how much of the input each
192-number merged token keeps, for every saved checkpoint under Bee `~/results_data/column_encoder/` (79
trained, plus an untrained random encoder and a pixel control). Code: `tools/probes/retained_info.py`,
`tools/probes/encoder_probe.py --layout`. Data: Bee `~/results_data/column_encoder/retained/retained_all.json`,
`readout_all/*.json`. Page with the chart and full table: https://claude.ai/artifact/LH3zepBsPvYmvAYF2o5gWK

## Method

- A ridge map (λ 1e-3, standardized tokens) from the 192 numbers to a target. It is fitted on 1,000 training
  clips (80,000 tokens) and scored as R² on 500 held-out clips (40,000 tokens), 6 frames each.
- The four targets:
  - **pixels**: the token's 16×16 region, both frames;
  - **detail**: pixels minus their 2×2-block blur;
  - **change**: newest frame minus previous;
  - **merger input**: the residual merger's 768 numbers, or 2,048 fixed random columns of the MLP-input
    merger's 4,608 units. It is not comparable across the two merger types.
- Standardized R² is reported. Raw R² differs by under 0.01 on pixels, detail and change.
- Readout is the standard probe (3,000 / 1,500 clips, ±0.8 pt). The MLP-input mergers take theirs from
  their training log, which used the same probe.

## Results (standardized R²; readout)

| encoder | pixels | detail | change | readout |
|---|---|---|---|---|
| pixel control (newest frame 8×8×3) | 0.93 | 0.26 | 0.06 | 11.7% |
| untrained random encoder | 0.89 | 0.29 | 0.17 | 10.4% |
| random init, skip (copy + columns), 20 min | 0.90 | 0.31 | 0.25 | 11.7% |
| random init, target-weighted loss floor 1.0, skip, 20 min | 0.89 | 0.30 | 0.25 | 12.3% |
| random init, uniform squared error + member, 20 min | 0.92 | 0.29 | 0.24 | 12.7% |
| random init, target-weighted loss floor 1.0, member, 20 min | 0.88 | 0.24 | 0.18 | 16.5% |
| blocks + predictive energy (+ task), 10.2k / 40k steps | 0.89 / 0.87 | 0.20 / 0.15 | 0.18 / 0.09 | 15.8% / 15.1% |
| ↳ merger JEPA, 10k / 40k base | 0.87 / 0.88 | 0.17 / 0.19 | 0.03 / 0.04 | 15.5% / 16.3% |
| ↳ merger VICReg | 0.84 / 0.88 | 0.21 / 0.22 | 0.00 / 0.00 | 14.9% / 14.6% |
| ↳ merger JEPA+VICReg | 0.88 / 0.88 | 0.16 / 0.17 | 0.38 / 0.37 | 12.9% / 12.1% |
| ↳ merger VAE | 0.89 / 0.88 | 0.22 / 0.18 | 0.17 / 0.17 | 14.0% / 14.4% |
| energy only (no task loss), SGD, 10.2k → 40k (blocks; MLP units the same) | 0.65 → 0.83 | 0.09 → 0.26 | 0.03 → 0.16 | 11.1% → 11.7% |
| energy only, Adam, 40k (blocks / MLP units) | 0.61 / 0.52 | 0.02 / 0.01 | 0.00 / 0.00 | 6.5% / 5.5% |
| MLP-unit columns, copy energy target, 40k | 0.40 | 0.01 | 0.00 | 2.1% |
| zero init (all batches) | 0.67–0.87 | 0.07–0.15 | 0.01–0.08 | 6–10% |
| random init (same early batches) | 0.87–0.92 | 0.21–0.31 | 0.13–0.25 | 11.7–16.5% |

The other 50 checkpoints are in the page's table.

Rank correlation of readout with each target over all 80 encoders: pixels 0.74, detail 0.72, change 0.68,
merger input −0.16.

## Reading

- Encoders that lose nearly everything have low readouts: collapse (energy-only Adam, MLP copy-energy) and
  zero init. Above that, keeping more detail or motion does not raise readout. The untrained encoder and the
  skip runs keep the most and have middling readouts.
- Merger objectives choose what is kept. VICReg and JEPA drop motion (change 0.00–0.04) and have the best
  readouts of their group. JEPA+VICReg keeps 2–4× its base's motion and loses about 3 readout points.
- Readout measures class information that a mean-pooled linear probe finds, not total information. Which one
  matters depends on what the merged tokens feed.

## Open

- One run per setting; steps differ across runs (the 20-minute batches stopped near 1,100 steps).
- A linear map gives a lower bound on what is kept; a nonlinear decoder could find more.

## Chosen default (user, 2026-12-22)

Blocks + predictive energy with a JEPA+VICReg merger: the two settings that stood out on change kept, and
enough for the AI's input side. `examples/video_column_pretrain.py` now defaults to:
- block columns with the input member and the uniform loss;
- energy target "predict", outside Adam (`--energy-sgd 3e-3`);
- pixels in [0, 1] and lr 3e-4.

`--init` is still required. `--no-energy` switches the energy target to none. `examples/merger_pretrain.py`
now defaults to `--objective jepa_vicreg`.
