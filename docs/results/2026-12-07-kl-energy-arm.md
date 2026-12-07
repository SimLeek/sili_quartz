# energy's KL priors inside EnergyDynamics, with and without the setpoint error (2026-12-07)

Follow-up to [the KL duplicates sim](2026-12-06-kl-duplicates-sim.md), from the PR #8 review:
energy.py's KL was a hard-count value with no gradient, while the sim's soft-count KL was the
proven one. Since 7d4848a, energy.py holds the KL functions (`kl_bernoulli`, `soft_active`,
`population_kl`, `unit_kl`) and the sim imports them.

**Same code, same result.** The none / population / unit / both arms reproduce the 2026-12-06
JSONs bit for bit in all 6 cells (w_kl 0.01 / 0.05 / 0.2 x noise 0.01 / 0.05). So the sim's
result is now a claim about the code the model runs.

**The energy arm** wraps the SAE's hidden layer in EnergyDynamics:
- both priors at w_kl;
- p = 1, dead zone, fire / shut-off with reset to zero, energy noise;
- dosed as the model's sites are: drive = cost x running mean |h| (cost 0.5), decay = drive / 40;
- the sim's pre-activation noise kept.

Setup otherwise as before: 20 seeds, 3000 Adam steps, 24 units, 16 features, 4 planted
duplicate pairs. Data: [`data/kl_duplicates_sim/energy_arm/`](data/kl_duplicates_sim/energy_arm/),
[`data/kl_duplicates_sim/energy_setpoint/`](data/kl_duplicates_sim/energy_setpoint/).

## Two broken first attempts (kept so the setup is clear)

- **Fixed dose** (EnergyDynamics' doctest drive 0.15, cost 0.08) against |h| ~ 0.04: about 95% of
  outputs were forced to the constant 2. Every planted pair survived (1.0), 0 features were
  recovered, and duplicates output the same constant. That tested the dose, not the prior.
- **Balanced dose, setpoint error at reactivity 0.01, setpoint 1:** every activation went to 0 within
  500 steps (recon 0.066 = the data's variance). Balanced energy sits near 0, below the setpoint,
  which the setpoint error reads as "too busy". It is a sum over all 6144 entries against a mean
  reconstruction loss.

## Raw results (step 3000, mean (sd) over 20 seeds)

Energy arm, setpoint error off, all 6 cells:

| w_kl, noise | none: planted alive | both: planted alive | energy: planted alive | energy: dup_share | energy: recovered (of 16) | both: recovered | energy: recon | both: recon |
|---|---|---|---|---|---|---|---|---|
| 0.01, 0.01 | 0.59 | 0.05 | 0.075 (0.14) | 0.0047 | 9.0 (1.7) | 11.25 | 0.0007 | 0.0001 |
| 0.01, 0.05 | 0.375 | 0.025 | 0.075 (0.16) | 0.0036 | 9.7 (1.8) | 13.8 | 0.0009 | 0.0001 |
| 0.05, 0.01 | 0.59 | 0.0 | 0.125 (0.15) | 0.0043 | 13.75 (2.4) | 15.15 | 0.0012 | 0.0001 |
| 0.05, 0.05 | 0.375 | 0.0125 | 0.075 (0.14) | 0.0029 | 14.05 (2.0) | 15.4 | 0.0018 | 0.0001 |
| 0.2, 0.01 | 0.59 | 0.0 | 0.10 (0.15) | 0.0018 | 13.55 (1.9) | 15.75 | 0.0027 | 0.0009 |
| 0.2, 0.05 | 0.375 | 0.0 | 0.0375 (0.09) | 0.0007 | 14.15 (1.7) | 15.45 | 0.0034 | 0.0015 |

Both KLs plus the setpoint error (user: "ideally both setpoint and both KL"; the setpoint can be
lowered), cell w_kl 0.05, noise 0.05:

| reactivity | setpoint | planted alive | dup_share | recovered (of 16) | recon |
|---|---|---|---|---|---|
| 1e-4 | 0 | 0.0 (0.0) | 0.0013 | 15.8 (0.4) | 0.0018 |
| 1e-4 | 0.25 | 0.0 (0.0) | 0.0009 | 15.7 (0.7) | 0.0021 |
| 1e-4 | 0.5 | 0.0125 (0.05) | 0.0020 | 15.8 (0.5) | 0.0024 |
| 1e-4 | 1.0 | 0.025 (0.08) | 0.0009 | 15.85 (0.4) | 0.0033 |
| 1e-3 | 0 | 0.0 (0.0) | 0.0002 | 14.65 (1.1) | 0.0079 |
| 1e-3 | 0.25 | 0.0 (0.0) | 0.0 | 14.25 (1.4) | 0.0118 |
| 1e-3 | 0.5 | 0.0 (0.0) | 0.0 | 14.85 (1.0) | 0.0127 |
| 1e-3 | 1.0 | 0.0375 (0.12) | 0.0007 | 11.25 (2.6) | 0.0239 |
| 1e-2 | 0 | 0.0125 (0.05) | 0.0027 | 4.75 (1.7) | 0.0657 |
| 1e-2 | 0.25 | 0.0 (0.0) | 0.0006 | 3.3 (1.5) | 0.0663 |
| 1e-2 | 0.5 | 0.0 (0.0) | 0.0003 | 1.55 (1.4) | 0.0661 |
| 1e-2 | 1.0 | 0.0 (0.0) | 0.0 | 0 (0) | 0.0721 |

## What the numbers show

1. **The prior still kills duplicates inside the energy system.** Planted pairs alive fall from
   0.375-0.59 (none) to 0.04-0.125 (energy, setpoint off), against 0-0.05 for the plain prior.
   The gate, dead zone and fire / shut-off cost some: fewer features are recovered (9-14 vs
   11-16) and reconstruction is 2-18x worse.
2. **With the setpoint error at reactivity 1e-4, both KLs and the setpoint work together.** No
   planted pair survives at setpoint 0-0.25, and 15.7-15.85 features are recovered, more than
   without the setpoint error (14.05) and as many as the plain prior (15.4). Reconstruction is
   still worse than the plain prior (0.0018-0.0033 vs 0.0001).
3. **Reactivity sets whether the code survives, and the setpoint sets how well.** At 1e-2 the code
   collapses at every setpoint (recon ~ the data's variance). At 1e-3 and 1e-4 a lower setpoint
   gives lower recon: setpoint 1.0 is the worst at both (0.0239 and 0.0033). That fits balanced
   energy sitting near 0.
4. Pinned in `tests/test_kl_duplicates_sim.py`: both, energy, and energy with reactivity 1e-4 and
   setpoint 0.25 must keep mean planted alive <= 0.1 over 3 seeds at 1500 steps; none must keep
   >= 0.25.

**Limits:** one toy SAE, with the setpoint error summed over 6144 entries. The usable reactivity
depends on that count, so it does not carry over to the model as a number. Different setpoint
curves (the user's other suggestion) are not tried yet. The scan energy that training runs has
no KL yet (TODO).
