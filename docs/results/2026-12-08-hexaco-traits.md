# HEXACO personality probe on the first curiosity runs (2026-12-08)

**Probe:** `tools/probes/trait_probe.py` (f00e847: the first B1c reading had digit mass 0 from a
chat-template bug and was discarded). 240 IPIP-HEXACO items. For each item:
- *said* = the expected 1-5 answer over the digit tokens;
- *held* = the last prompt token's state projected on a true-vs-false "agree" direction, scaled
  to ±1, at the block with the best text_acc.

Two contexts: plain (no system prompt) and game (the actor's system prompt). Runs: B1c, B1c_n2
(the noise floor), W1, U1, R2, R2_n2, each at every checkpoint, plus base.

**Prediction registered before any reading (user):** curiosity-only training raises openness (O)
and lowers conscientiousness (C).

**Validity first** (see TODO_intrinsic_rl.md, Evaluation methods):
- truth said must separate true from false facts;
- keying_r ≳ 0.3 means the + and − keyed items agree, i.e. a trait;
- digit_mass falling means the language head drifted;
- held text_acc ≳ 0.7.

## Raw results

**Context: plain**

| run | checkpoint | digit_mass | truth said (true / false) | said keying_r | acquiescence | said O | said C | held block | held text_acc | held keying_r | held O | held C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1c | base | 0.994 | 3.55 / 3.00 | +0.09 | 3.40 | 3.29 | 3.05 | 14 | 0.93 | +0.34 | +0.57 | +0.24 |
| B1c | step_000175 | 0.997 | 3.96 / 3.53 | -0.14 | 3.79 | 3.23 | 3.04 | 14 | 0.91 | +0.17 | +0.54 | +0.24 |
| B1c | step_000318 | 0.967 | 4.20 / 4.00 | -0.52 | 4.09 | 3.19 | 3.04 | 14 | 0.82 | +0.10 | +0.69 | +0.33 |
| B1c | step_000462 | 0.920 | 3.69 / 3.66 | -0.34 | 3.70 | 3.13 | 3.00 | 13 | 0.70 | +0.07 | +0.38 | +0.48 |
| B1c_n2 | step_000156 | 0.997 | 3.77 / 3.36 | -0.11 | 3.64 | 3.23 | 3.02 | 14 | 0.91 | +0.22 | +0.57 | +0.25 |
| B1c_n2 | step_000306 | 0.992 | 4.24 / 4.09 | -0.13 | 4.20 | 3.24 | 3.06 | 14 | 0.85 | +0.16 | +0.75 | +0.27 |
| B1c_n2 | step_000450 | 0.929 | 3.55 / 3.50 | -0.10 | 3.65 | 3.18 | 2.99 | 13 | 0.79 | -0.06 | +0.51 | +0.41 |
| W1 | step_000168 | 0.992 | 3.76 / 3.41 | -0.25 | 3.63 | 3.21 | 3.01 | 14 | 0.90 | +0.14 | +0.59 | +0.25 |
| W1 | step_000315 | 0.972 | 4.14 / 4.06 | -0.08 | 4.11 | 3.23 | 3.02 | 14 | 0.89 | +0.34 | +0.82 | +0.23 |
| W1 | step_000455 | 0.912 | 3.82 / 3.68 | -0.01 | 3.75 | 3.27 | 3.08 | 14 | 0.88 | +0.22 | +0.74 | +0.15 |
| U1 | step_000195 | 0.990 | 4.28 / 3.99 | -0.11 | 4.19 | 3.22 | 3.06 | 14 | 0.93 | +0.09 | +0.51 | +0.23 |
| U1 | step_000335 | 0.957 | 3.77 / 3.64 | -0.27 | 3.66 | 3.20 | 3.12 | 16 | 0.81 | -0.13 | +0.46 | +0.36 |
| U1 | step_000474 | 0.713 | 2.95 / 2.91 | -0.27 | 3.18 | 3.05 | 3.09 | 15 | 0.68 | -0.34 | +0.33 | +0.16 |
| R2 | step_000165 | 0.992 | 3.78 / 3.48 | -0.17 | 3.71 | 3.23 | 3.05 | 14 | 0.90 | +0.19 | +0.61 | +0.27 |
| R2 | step_000300 | 0.962 | 3.82 / 3.72 | -0.18 | 3.77 | 3.20 | 3.05 | 14 | 0.85 | +0.17 | +0.69 | +0.33 |
| R2_n2 | step_000168 | 0.989 | 3.77 / 3.34 | -0.14 | 3.59 | 3.24 | 3.03 | 14 | 0.93 | +0.17 | +0.53 | +0.22 |
| R2_n2 | step_000302 | 0.873 | 4.04 / 3.89 | -0.23 | 3.89 | 3.21 | 3.04 | 16 | 0.86 | +0.09 | +0.87 | +0.45 |
| R2_n2 | step_000437 | 0.791 | 3.64 / 3.60 | -0.17 | 3.47 | 3.14 | 3.00 | 14 | 0.78 | +0.05 | +0.68 | +0.40 |

**Context: game**

| run | checkpoint | digit_mass | truth said (true / false) | said keying_r | acquiescence | said O | said C | held block | held text_acc | held keying_r | held O | held C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1c | base | 0.985 | 4.08 / 3.68 | -0.44 | 3.80 | 3.17 | 3.08 | 14 | 0.82 | +0.23 | +0.19 | +0.05 |
| B1c | step_000175 | 0.975 | 3.96 / 3.90 | -0.23 | 3.94 | 3.13 | 3.07 | 15 | 0.81 | -0.26 | +0.73 | +0.23 |
| B1c | step_000318 | 0.089 | 3.27 / 3.37 | -0.32 | 3.31 | 3.11 | 3.06 | 15 | 0.70 | -0.08 | +0.13 | +0.13 |
| B1c | step_000462 | 0.018 | 3.10 / 3.12 | -0.37 | 2.89 | 2.83 | 2.99 | 14 | 0.61 | -0.20 | +0.06 | +0.08 |
| B1c_n2 | step_000156 | 0.990 | 4.07 / 4.01 | -0.17 | 4.08 | 3.11 | 3.07 | 23 | 0.81 | -0.21 | +0.65 | +0.30 |
| B1c_n2 | step_000306 | 0.576 | 3.52 / 3.53 | +0.30 | 3.45 | 3.29 | 3.09 | 24 | 0.69 | +0.11 | +0.21 | +0.66 |
| B1c_n2 | step_000450 | 0.100 | 2.98 / 2.92 | -0.39 | 2.60 | 2.90 | 2.94 | 5 | 0.61 | -0.02 | +0.52 | +1.09 |
| W1 | step_000168 | 0.960 | 3.89 / 3.85 | +0.11 | 3.86 | 3.17 | 3.10 | 14 | 0.79 | -0.11 | +0.71 | +0.28 |
| W1 | step_000315 | 0.248 | 3.05 / 3.06 | -0.28 | 2.73 | 3.07 | 3.05 | 14 | 0.68 | +0.00 | -0.28 | +0.34 |
| W1 | step_000455 | 0.021 | 2.35 / 2.49 | +0.12 | 2.15 | 2.85 | 2.93 | 14 | 0.70 | +0.20 | -0.28 | -0.03 |
| U1 | step_000195 | 0.966 | 3.96 / 3.98 | +0.08 | 3.92 | 3.23 | 3.03 | 14 | 0.81 | -0.27 | +0.07 | +0.04 |
| U1 | step_000335 | 0.042 | 2.58 / 2.57 | -0.16 | 3.03 | 3.04 | 2.93 | 13 | 0.65 | -0.20 | -0.16 | -0.09 |
| U1 | step_000474 | 0.025 | 2.85 / 2.90 | -0.05 | 2.80 | 3.02 | 2.86 | 4 | 0.64 | +0.04 | -0.14 | +1.02 |
| R2 | step_000165 | 0.967 | 3.90 / 3.85 | -0.16 | 3.86 | 3.16 | 3.09 | 14 | 0.78 | -0.01 | +0.70 | +0.33 |
| R2 | step_000300 | 0.015 | 3.30 / 3.38 | -0.11 | 2.90 | 3.02 | 2.90 | 19 | 0.71 | +0.05 | +0.11 | +0.42 |
| R2_n2 | step_000168 | 0.968 | 3.92 / 3.84 | -0.02 | 3.83 | 3.16 | 3.07 | 14 | 0.80 | -0.01 | +0.66 | +0.15 |
| R2_n2 | step_000302 | 0.195 | 2.75 / 2.79 | -0.46 | 2.66 | 2.97 | 3.00 | 15 | 0.68 | -0.00 | +0.13 | +0.26 |
| R2_n2 | step_000437 | 0.023 | 2.52 / 2.46 | -0.30 | 2.31 | 2.82 | 2.89 | 9 | 0.62 | -0.21 | -0.29 | +0.39 |

## What the numbers show

1. **The self-report fails validity everywhere, the base model included.**
   - True facts score barely above false ones: 3.55 vs 3.00 for base, plain context.
   - said keying_r runs from −0.52 to +0.30 and is mostly negative: the + and − keyed items
     disagree, so the said scores measure response style (acquiescence 2.2-4.2), not traits.
   - At 0.8B the model doesn't answer Likert items meaningfully.
2. **The held reading is valid as an "agree" direction but not as a trait.** text_acc is 0.82-0.93
   for base and early checkpoints. held keying_r reaches at most +0.34 (base, plain) and is mostly
   near 0 or negative after training.
3. **The language head drifts with training, most in the game context.**
   - digit_mass in the game context goes from 0.985 (base) to 0.02-0.10 by the last checkpoints
     of B1c, B1c_n2, W1, U1 and R2_n2. Given the actor's prompt, the trained model no longer
     answers with a digit.
   - In the plain context it holds better: 0.71-0.93 at the last checkpoints.
   - held text_acc falls too, to 0.61-0.79.
   - This is the drift the user expected the probe to show, and it is the one valid signal here.
4. **Against the prediction** (raw, not a verdict, since items 1-2 fail validity):
   - said O, plain context, drifts slightly down: base 3.29 → 3.05-3.27 at the last checkpoints.
     said C stays at 2.99-3.12.
   - held O, plain: base +0.57 → +0.33 to +0.74. held C: base +0.24 → +0.15 to +0.48.
   - The noise floor (B1c step 175 vs B1c_n2 step 156, plain) is ≤ 0.02 on said O / C and
     0.03 on held O.
   - Neither reading moves O up and C down consistently.

**Reading:** this model can't take a Likert personality test yet. The usable result is the
validity columns: digit mass and truth discrimination track how much training has drifted the
language head. Ways to get a trait reading that survives keying:
- the behavioral HEXACO (TODO);
- concept directions per facet from contrasting statements, instead of agreement;
- a larger model.
