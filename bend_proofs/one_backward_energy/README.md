# One backward for task + energy gradients

Question (user, 2026-12-20): the column encoder's "energy outside Adam" step runs two backwards: the task's
alone (for Adam's moments), then energy's alone (applied as plain SGD). Can the same step be computed with
one backward, or is there a reason it cannot, beyond PyTorch?

Energy's gradient enters the backward at its sites as a cotangent computed in the forward (setpoint error,
wake, KL: none read the task's gradient). A backward is a vector-Jacobian product, linear in its cotangent.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 6 check, < 1 s; false variants (law 2's 3 -> 2,
law 3's m e -> l e, law 4's t + e -> t + t, law 5's L + L -> L + 1 + L) fail).** One whole number j stands
for the whole chain of layer Jacobians (a product of linear maps is one linear map).

| | law | what it says |
|---|---|---|
| A | 1 `one_backward_sees_the_sum` | task 4 + energy 0 and task 0 + energy 4 give the same single backward, for every j |
| A | 2 `adam_step_needs_the_split` | Adam on the task part (its first step is the sign) + SGD on energy's: steps 1 and 4 for those two splits |
| B | 3 `sgd_mixes_into_one_cotangent` | lr j t + lr_e j e = j (lr t + lr_e e), for all values |
| C | 4 `pair_channels_split_the_sum` | a backward carrying (t, e) as two channels returns (j t, j e), which sum to j (t + e) |
| C | 5 `pair_costs_two_backwards` | L layers x 2 channels = L + L products: the same arithmetic as two backwards |
| D | 6 `local_energy_drops_earlier_layers` | energy applied to the site's own weights only gives an earlier layer 0 instead of j e |

**What follows.**

1. **One ordinary backward cannot do it, in any framework** (laws 1-2): it carries one cotangent, so it
   returns only the sum, and the step (Adam on one part, SGD on the other) is not a function of the sum.
   The split is forced by Adam's nonlinearity alone: were both plain SGD, one backward with the mixed
   cotangent lr t + lr_e e would give the step exactly (law 3).
2. **One traversal carrying both cotangents does it exactly** (law 4): `energy_scan.paired_backward`
   (ScanEnergy `record_injections`, autograd's batched gradients). It does the same products as two
   backwards (law 5); it saves the second traversal and the retained graph, not the arithmetic.
   `tests/test_column_encoder.py::test_paired_backward_matches_two_backwards` checks it against the two
   backwards on the same forward.
3. **Local energy (law 6) is a different update**, not the same one made cheaper.

**Measured** (Bee P40, 64 x 64 UCF101 clips, batch 16, 150 steps, one run at a time, ms per step):
no energy 107, energy in Adam 199, energy outside Adam with two backwards 266, with the paired backward 283.
Energy's own forward and injections cost about 92 ms of the 160 ms extra; the second backward about 68.
The paired backward is not faster here (its batched ops do the same arithmetic plus vmap overhead), so the
pretraining script keeps two backwards as its default (`--energy-backward two|paired`).
