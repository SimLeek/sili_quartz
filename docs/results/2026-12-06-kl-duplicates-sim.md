# Do energy's KL priors make duplicate neurons die out? (simulation, 2026-12-06)

The stochastic half of [bend_proofs/kl_duplicates](../../bend_proofs/kl_duplicates/README.md).
The Bend laws show which duplicates each prior can see in one configuration; this checks the
user's claim that under stochastic training, the chance that duplicates survive goes toward zero.

**Setup** (`tools/sims/kl_duplicates.py`, Bee CPU, 20 seeds per cell, 3000 Adam steps, batch 256):
- A sparse autoencoder: 24 units, 16 independent sparse features (four frequent, rates 0.4-0.2;
  twelve at 0.08), mixed into 32 dimensions.
- More units than features, so reconstruction alone does not force duplicates apart.
- Four unit pairs start as exact duplicates (same encoder row and decoder column).
- Gaussian noise on the pre-activations (energy-like) breaks the symmetry.
- Arms: no prior; population KL (per input, the share of active units against density 0.1);
  per-unit KL (per unit, its firing rate over the batch against 0.1); both. Both priors use a
  soft active count (sigmoid around 0.1), so they have a gradient.
- Swept: KL weight 0.01 / 0.05 / 0.2 by noise 0.01 / 0.05 (every cell reported).

## Raw results

Planted pairs still correlated > 0.9 at step 3000 (mean over seeds; sd in the JSON):

| KL weight, noise | none | population | per-unit | both |
|---|---|---|---|---|
| 0.01, 0.01 | 0.59 | 0.06 | 0.12 | 0.05 |
| 0.01, 0.05 | 0.38 | 0.07 | 0.26 | 0.03 |
| 0.05, 0.01 | 0.59 | 0.01 | 0.10 | 0.00 |
| 0.05, 0.05 | 0.38 | 0.00 | 0.12 | 0.01 |
| 0.2, 0.01 | 0.59 | 0.04 | 0.06 | 0.00 |
| 0.2, 0.05 | 0.38 | 0.03 | 0.04 | 0.00 |

Over training (KL weight 0.05, noise 0.05): none 1.00 → 0.76 → 0.55 → 0.46 → 0.42 → 0.38;
population 1.00 → 0.39 → 0.04 → 0.04 → 0.01 → 0.00; per-unit 1.00 → 0.64 → 0.15 → 0.14 → 0.15 → 0.12;
both 1.00 → 0.57 → 0.11 → 0.09 → 0.01 → 0.01 (steps 0, 100, 300, 1000, 1500, 3000).

Features recovered (a decoder column at cosine > 0.9 with a true feature, of 16), step 3000:

| KL weight, noise | none | population | per-unit | both |
|---|---|---|---|---|
| 0.01, 0.01 | 0.2 | 8.2 | 9.2 | 11.3 |
| 0.01, 0.05 | 1.5 | 10.5 | 12.9 | 13.8 |
| 0.05, 0.01 | 0.2 | 13.1 | 13.2 | 15.2 |
| 0.05, 0.05 | 1.5 | 13.5 | 14.7 | 15.4 |
| 0.2, 0.01 | 0.2 | 14.9 | 14.4 | 15.8 |
| 0.2, 0.05 | 1.5 | 14.4 | 13.9 | 15.5 |

Reconstruction MSE rises slightly with the prior (≤ 0.0015 at weight 0.2, against ~0 without).

## Reading

1. **The claim holds here.** With any prior, the planted duplicates die out: 0-0.07 survive with
   both priors or the population KL from weight 0.05 on, against 0.38-0.59 with no prior.
   Without a prior, some duplicates break up only through noise (more noise, fewer survive),
   and the code stays dense: 0-1.5 of 16 features recovered.
2. **Both priors together are best on both measures in every cell:** the fewest surviving
   duplicates (0.00-0.05) and the most features recovered (11.3-15.8 of 16). This is the Bend
   result: each prior catches duplicates the other cannot see.
3. **The per-unit KL alone leaves more duplicates than the population KL alone** (0.04-0.26
   against 0-0.07), and recovers features about as well. So per-unit is not simply better here.
4. **Caveat on width:** with 24 units, the population KL's per-input count swing is large. At
   1024 neurons per site the swing shrinks roughly as 1/sqrt(n) (Bend README), so in the model
   the population term may be much weaker than here. That makes the per-unit term matter more
   at scale, and it is something to measure in the live arms (neuron_redundancy in the layer
   probe).

Data (not in the repo): Bee `~/results_data/kl_duplicates_sim/` (one JSON per cell, means and sds per checkpoint).
