# Does energy's KL prior separate neurons? Population KL vs per-unit KL

Question (user, 2026-12-06): energy's KL term should push neurons toward each representing its
own concept, VAE-like, though not 100 %. A duplicate pair can satisfy it in one instance, but
under stochastic training across many inputs the chance that duplicates survive should go to
zero. Energy-based exploration won the curiosity tournament, so this is core to it.

**The two priors.**
- **Population KL (ours, `energy.py`):** on each token, the share of active units against the
  target density d: precision * KL(share || d). Track A runs have it off: the scan energy runs at
  p = 1 with no KL, and in the torch port kl_val is computed from a count, so it carries no
  gradient.
- **Per-unit rate KL (sparse autoencoder style):** each unit's firing rate over inputs against d.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 11 check; a false variant fails).**
KL values are compared exactly through exp(m KL) as whole-number fractions (no logs), at d = 1/4.

- **Case 1 (laws 6-9): duplicates with balanced rates.** Two inputs, A on input 1 and B on input 2.
  Duplicates (both units on A) against distinct units (one on A, one on B): both have rates
  (1/2, 1/2), so **per-unit KL is blind** (equal penalties). The per-token active share swings
  (1, 0) against (1/2, 1/2), so the **population KL penalizes the duplicates** (256/9 against 16/9).
- **Case 2 (laws 10-11): duplicates of a frequent feature.** Four inputs, A on three of them.
  Duplicates have rates (3/4, 3/4) against (3/4, 1/4) for distinct units: the **per-unit KL
  penalizes the duplicates** (81 against 9), because both copies sit above d.
- **Case 3 (no computation): both are blind.** A duplicate pair and two distinct features that
  always occur together fire identically, so every rate-based prior gives them the same
  penalty. Only the content (the task gradient) separates them; the prior sets the budget.

**Conclusions.**

1. Neither KL dominates: each one catches duplicates the other cannot see (cases 1 and 2), so
   the per-unit version is not simply better, and the two are complementary. Using both is an arm.
2. The population KL's signal comes from the per-token count swinging. With n units, that swing
   shrinks roughly as 1/sqrt(n). At 1024 neurons per site it is weak per token and only adds up
   over many tokens. The per-unit rate signal does not shrink with n.
3. "Duplicates die out with probability → 1" needs the task gradient plus noise, on top of the
   prior (case 3). That claim is stochastic, so it is tested by simulation, not by a closed
   proof: [simulation results](../../docs/results/2026-12-06-kl-duplicates-sim.md): with either
   prior the planted duplicates die out (both priors: 0-5 % survive), against 38-59 % without.
4. In track A nothing applies either prior today. Turning one on means a differentiable KL in the
   scan energy (a soft count) and p < 1 or a density target.

`bend PROOF.bend --verdict` (rechecked by the proven Lean 4.34.0 kernel): ALL PROOFS CHECK.
