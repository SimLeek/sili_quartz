# Setpoint error vs KL priors on duplicate neurons: bounds (2026-12-08)

**Question (user, 2026-12-07):** the KL priors remove duplicate neurons. The setpoint error is
for exploration and rest, but may fight to keep duplicates. Where does the combination work?

Sign results for one pair are proven in [bend_proofs/setpoint_vs_kl](../../bend_proofs/setpoint_vs_kl/README.md).
The setpoint error is convex in how a feature is split between two units, with its minimum at the
duplicate, and the setpoint s cancels from that. Per-unit KL also prefers a duplicate over a
silent spare for features firing below q* (between 2d and 8d/3). This page tests whether training
follows those end-state comparisons, and measures where the setpoint stops helping.

**Setup:** `tools/sims/kl_duplicates.py`, Bee CPU, 10 seeds, 3000 steps, w_kl 0.05, noise 0.05,
setpoint 0.25. Energy arm as in [the energy-arm results](2026-12-07-kl-energy-arm.md): dosed
drive = cost x mean |h|, decay = drive / decay_div. alpha = the share of a planted pair's
activation mass carried by its first unit (1/2 = equal shares). Data:
Bee `~/results_data/setpoint_vs_kl/` (not in the repo).

## 1. How planted pairs come apart (traces, 4 pairs x 10 seeds)

| arm | planted alive at 50 / 200 / 500 / 3000 | mean abs(alpha - 1/2) at 500 / 3000 | both units on at 3000 | still duplicates at 3000 | recovered (of 16) | recon |
|---|---|---|---|---|---|---|
| no energy, no prior | 1.00 / 0.62 / 0.55 / 0.35 | 0.07 / 0.08 | 0.97 | 14 / 40 | 2.0 | 0.0000 |
| KL only (r = 0) | 0.82 / 0.47 / 0.25 / 0.10 | 0.12 / 0.10 | 1.00 | 4 / 40 | 13.4 | 0.0019 |
| setpoint only, r = 1e-4 | 0.97 / 0.45 / 0.03 / 0.00 | 0.18 / 0.05 | 1.00 | 0 / 40 | 15.7 | 0.0018 |
| setpoint only, r = 1e-3 | 0.97 / 0.45 / 0.20 / 0.00 | 0.31 / 0.11 | 0.92 | 0 / 40 | 10.3 | 0.0221 |
| both, r = 1e-4 | 0.78 / 0.17 / 0.00 / 0.00 | 0.05 / 0.03 | 1.00 | 0 / 40 | 15.9 | 0.0021 |
| both, r = 1e-3 | 0.95 / 0.40 / 0.20 / 0.00 | 0.28 / 0.05 | 1.00 | 0 / 40 | 14.5 | 0.0100 |

## 2. Where the setpoint stops helping (planted alive / recovered / recon; both KLs on)

T = tokens per step (batch), N = units, d = decay divisor (decay = drive / d, so delta / c = mean |h| / d).

| geometry | r = 0 | r = 1e-05 | r = 3e-05 | r = 0.0001 | r = 0.0003 | r = 0.001 | r = 0.003 | r = 0.01 |
|---|---|---|---|---|---|---|---|---|
| T256 N24 d40 | 0.10 / 13.4 / 0.0019 | 0.07 / 14.8 / 0.0014 | 0.05 / 15.4 / 0.0015 | 0.00 / 15.9 / 0.0021 | 0.00 / 15.8 / 0.0036 | 0.00 / 14.5 / 0.0100 | 0.00 / 5.6 / 0.0337 | 0.00 / 3.5 / 0.0640 |
| T64 N24 d40 | 0.03 / 13.3 / 0.0025 | 0.03 / 13.5 / 0.0023 | 0.05 / 14.8 / 0.0019 | 0.05 / 15.8 / 0.0016 | 0.03 / 15.8 / 0.0020 | 0.00 / 15.5 / 0.0038 | 0.00 / 14.3 / 0.0107 | 0.00 / 7.6 / 0.0352 |
| T1024 N24 d40 | 0.10 / 14.4 / 0.0015 | 0.05 / 15.3 / 0.0016 | 0.00 / 15.9 / 0.0021 | 0.03 / 15.8 / 0.0048 | 0.03 / 14.7 / 0.0108 | 0.03 / 5.0 / 0.0399 | 0.03 / 2.4 / 0.0657 | 0.00 / 0.7 / 0.0690 |
| T256 N48 d40 | 0.15 / 12.6 / 0.0012 | 0.15 / 15.2 / 0.0011 | 0.07 / 15.1 / 0.0013 | 0.03 / 15.3 / 0.0021 | 0.10 / 15.7 / 0.0045 | 0.00 / 13.3 / 0.0157 | 0.00 / 5.6 / 0.0454 | 0.00 / 3.1 / 0.0645 |
| T256 N96 d40 | 0.33 / 2.4 / 0.0010 | 0.17 / 11.6 / 0.0011 | 0.12 / 13.5 / 0.0015 | 0.10 / 14.6 / 0.0024 | 0.10 / 14.6 / 0.0077 | 0.00 / 9.1 / 0.0275 | 0.00 / 3.2 / 0.0550 | 0.00 / 1.0 / 0.0654 |
| T256 N24 d10 | 0.07 / 14.8 / 0.0013 | 0.05 / 14.7 / 0.0013 | 0.05 / 15.3 / 0.0013 | 0.00 / 15.6 / 0.0017 | 0.00 / 15.3 / 0.0025 | 0.00 / 14.5 / 0.0075 | 0.00 / 8.8 / 0.0277 | 0.03 / 4.5 / 0.0643 |
| T256 N24 d160 | 0.07 / 13.4 / 0.0020 | 0.07 / 14.6 / 0.0017 | 0.05 / 15.4 / 0.0015 | 0.00 / 15.9 / 0.0022 | 0.00 / 15.8 / 0.0038 | 0.03 / 14.5 / 0.0113 | 0.00 / 7.0 / 0.0337 | 0.05 / 2.8 / 0.0655 |

Duplicate share over all unit pairs (corr > 0.9) falls with r in every geometry. For example,
N = 96: 0.018 at r = 0, 0.0071 at 1e-4, 0.0002 at 1e-3.

## What the numbers show

1. **Pairs separate by reassignment, not by one unit dying.** In every arm both units of a pair stay
   on (0.92-1.00) at nearly equal activity: mean |alpha - 1/2| is 0.03-0.11 at the end. They stop
   carrying the same thing instead (correlation below 0.9). The proven end-state comparison
   (duplicate vs one unit silent) is not the path training takes.
2. **The setpoint helps remove duplicates in this toy; it doesn't fight it.**
   - Setpoint alone, with no KL, leaves 0 of 40 planted pairs, against 4 of 40 with the KL alone
     and 14 of 40 with neither.
   - It recovers more features than the KL alone (15.7 vs 13.4).
   - In the overcomplete layer (96 units, 16 features) it lifts recovery from 2.4 to 14.6 at
     r = 1e-4 and lowers the duplicate share.
   - The convexity in the laws (equal shares) is what it does, keeping both units alive. The task
     gradient then makes the two units carry different things.
3. **The bound is collapse, and it scales as r x T.** The code collapses (recovered features fall,
   recon heads to the data's variance, ~0.066):
   - T = 64: between r = 3e-3 and 1e-2 (r x T between 0.19 and 0.64).
   - T = 256: between 1e-3 and 3e-3 (0.26-0.77).
   - T = 1024: between 3e-4 and 1e-3 (0.31-1.0).

   Reconstruction already worsens steadily from r x T ~ 0.03. The best codes (recovered >= 15.8,
   no planted pair left) sit at r x T ~ 0.02-0.03 in all three T.
4. **No dependence on delta / c,** and little on N. Decay divisors 10, 40 and 160 give the same
   table within noise, because energy sits at its clip (+-2), not in the linear band where the gain
   c / delta would enter. N = 48 and 96 collapse at about the same r as N = 24; N = 96 a little
   earlier.
5. **The setpoint s:** lower s gives lower recon at the same r (energy-arm results, setpoint
   sweep). By the laws, s does not change the split, only the layer's overall activity.

**Viable region in this toy:** r x T from about 0.01 to 0.1 (best near 0.02-0.03), collapse
above ~0.3, any decay divisor, low setpoint. The units that carry over are r x T (setpoint summed
over T tokens against a task loss averaged over them) relative to the task gradient. The
transferable check for the model is the ratio of the setpoint error's gradient norm to the task
loss's gradient norm at the energy sites, logged in training and kept in the range where this toy
works. That ratio is not measured here yet (TODO).

**Limits:** energy sat after a ReLU here, which blocks the setpoint's and forced firing's gradient to a dead unit; the model's energy sites are SiLU ([capacity, section 4](2026-12-08-capacity.md)). One toy SAE, 10 seeds per cell. "Duplicates" means planted pairs plus correlation >
0.9. The overcomplete case uses random extra units, not the structured redundancy of a
pretrained model.
