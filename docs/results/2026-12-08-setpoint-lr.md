# Setpoint error vs learning rate, and cheaper ways to apply it (2026-12-08)

Question (user): can we tell a helpful from a harmful learning rate for the setpoint's backprop?
And keep it cheap: no second optimizer. Sim: `tools/sims/setpoint_lr.py` (c81fe73, d932635), Bee
CPU, 5 seeds per cell, 3,000 steps, T = 256 tokens per step.

Model: x (32 dims, 16 sparse features) -> layer 1 (64 SiLU units, energy) -> decoder 1 (the task)
-> layer 2 (64 SiLU units, energy) -> decoder 2 with task weight `head` (0 = layer 2 gets no task
gradient, like the last block with --w-pg 0). Energy: EnergyDynamics defaults (both KLs, wake
gradient), p = 1. The setpoint error r/2 sum dev^2 is applied four ways:

| mode | what the setpoint moves | extra compute per step | optimizer state |
|---|---|---|---|
| adam | weights, through AdamW with the task (today) | none | none extra |
| split | weights, its own plain-SGD step (step = its gradient) | a second backward | none |
| bias | a per-unit threshold offset, closed form (intrinsic plasticity) | one elementwise pass | none (one vector per layer) |
| local | each layer's weights, closed form: W -= delta^T input, delta = r dev (-cost sign(h) silu'(z)) | one weight-gradient-sized matmul per layer, no backward | none |

The three parts of the setpoint's backprop: how often a unit fires (bias has only this), which
inputs it fires for (local adds it; it matches autograd's own-layer gradient to 4e-9), and the
cross-layer signal (only split and adam have it).

## Raw results

Each cell: decoder-1 fvu / layer-2 rarely on (% of units open on < 1 % of inputs) / layer-2
effective width (correlation matrix) / layer-2 per-step dz / std(z). "div" = fvu > 5 (diverged).

Layer 2 with no task gradient (head 0):

| r x T | mode | lr 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 |
|---|---|---|---|---|---|---|---|
| 0 | none | 0.012/6/12/0.00 | 0.003/18/12/0.01 | 0.005/22/12/0.03 | 0.014/21/8/0.07 | div/31/2/0.00 | div/35/2/0.00 |
| 0.003 | adam | 0.008/0/11/0.00 | 0.003/0/11/0.01 | 0.004/0/10/0.01 | 0.005/0/9/0.04 | 0.051/81/6/0.13 | 0.201/100/8/0.04 |
| 0.003 | split | 0.006/0/10/0.00 | 0.002/0/11/0.00 | 0.003/1/12/0.02 | 0.007/1/11/0.06 | div/22/6/0.00 | div/44/3/0.00 |
| 0.003 | bias | 0.028/0/10/0.00 | 0.006/0/11/0.01 | 0.004/0/11/0.03 | 0.010/1/9/0.06 | div/31/4/0.01 | div/51/3/0.02 |
| 0.003 | local | 0.006/0/10/0.00 | 0.003/0/12/0.01 | 0.004/1/11/0.02 | 0.005/0/11/0.05 | div/9/20/0.00 | div/48/2/0.02 |
| 0.03 | adam | 0.025/0/13/0.00 | 0.011/0/13/0.01 | 0.008/1/13/0.03 | 0.015/1/13/0.07 | 0.120/54/9/0.18 | 0.162/100/9/0.06 |
| 0.03 | split | 0.020/0/11/0.01 | 0.003/0/11/0.01 | 0.003/0/10/0.02 | 0.005/0/10/0.05 | 0.075/88/9/0.11 | div/32/4/0.01 |
| 0.03 | bias | 0.148/0/8/0.00 | 0.041/0/11/0.01 | 0.012/0/9/0.03 | 0.007/1/9/0.09 | div/21/5/0.00 | div/58/5/0.00 |
| 0.03 | local | 0.015/0/11/0.01 | 0.003/0/10/0.01 | 0.003/0/10/0.04 | 0.005/0/9/0.08 | 0.219/76/13/0.03 | div/26/15/0.00 |
| 0.3 | adam | 0.180/0/12/0.01 | 0.071/8/12/0.06 | 0.033/12/9/0.20 | 0.054/13/9/0.32 | 0.526/54/6/0.44 | 0.312/100/5/0.30 |
| 0.3 | split | 0.274/81/8/0.05 | 0.049/12/10/0.07 | 0.021/3/11/0.37 | 0.041/4/12/0.79 | 0.263/65/7/0.68 | 4.153/96/9/0.04 |
| 0.3 | bias | 0.069/0/6/0.06 | 0.029/1/7/0.20 | 0.018/1/7/0.24 | 0.013/0/8/0.31 | 0.031/99/7/0.11 | 0.129/79/7/0.00 |
| 0.3 | local | 0.231/79/9/0.05 | 0.048/0/3/0.14 | 0.027/0/6/0.37 | 0.018/0/11/0.30 | 0.181/86/9/0.55 | 0.128/98/13/0.02 |

head 0.05 and head 1 (layer 2 trained) are in the data files; at head 1 no arm closes layer 2 at
lr <= 3e-2, and every arm closes 47-100 % of it at lr >= 1e-1.

Setpoint share of the layer-2 weight gradient (rho, adam and split only; median over weights),
head 0: adam 0.45-0.51 at r x T 0.003, 0.58-0.72 at 0.03, 0.86-0.91 at 0.3.

## Reading

- The layer with no task gradient closes without a setpoint at ordinary learning rates (18-22 %
  rarely on at lr 3e-3 to 3e-2), as A7 did in the real model. Any of the four modes at r x T
  0.003-0.03 keeps it at 0-1 %.
- In the usable range (lr <= 3e-2, r x T 0.003-0.03) local and split tie for best fvu
  (0.003-0.005 from lr 3e-3), adam is close at r x T 0.003 and up to ~4x worse at 0.03, and bias
  is worst at a small lr (fvu 0.028 at r x T 0.003 and 0.148 at 0.03, lr 1e-3).
- Only the adam mode keeps lr >= 1e-1 from diverging (the capacity doc's "stable at a 30x lr"
  came from this path). Taking the setpoint out of Adam's step loses that. At lr >= 1e-1 every mode
  closes most of layer 2, so the stability buys a run that does not blow up, not a healthy one.
- r x T 0.3 costs the task in every mode (fvu up 3-20x at a small lr), consistent with
  check_reactivity. In the adam mode it shows as rho 0.86-0.91.
- dz / std(z) predicts closing for the adam mode while the layer is alive: at lr <= 3e-2 and
  r x T <= 0.03 (dz <= 0.07) layer 2 stays under 2 % rarely on; the cells at 0.11-0.44 come with
  8-81 %. A dead layer barely moves, so dz falls again after the collapse (lr 3e-1: dz 0.04-0.06
  at 100 % closed): read it together with the rarely-on share. It does not transfer to the
  decoupled modes (local and bias reach 0.3 at r x T 0.3 with 0 % closed).
- The learning-rate values themselves do not transfer to the real model (LoRA adapters, another
  scale: A8b closed at lr 1e-3). What can transfer is the measured readout: rho and dz / std(z).
