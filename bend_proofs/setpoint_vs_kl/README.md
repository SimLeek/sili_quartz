# Where does energy's setpoint error fight its KL priors over duplicate neurons?

Question (user, 2026-12-07): the KL priors remove duplicate neurons, and the setpoint is there for
exploration and rest, but it may fight to keep duplicates in some scenarios. Is there math that
gives the viable bounds?

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: all 15 check; `--verdict`: ALL PROOFS CHECK;
a false variant fails).** Sign results for one duplicate pair: a feature of activity A split
x + y = A between two units. The decoder makes up the split, so the priors decide.

- **Setpoint (laws 1-8).** With the scan dose (drive = cost x layer mean), a unit's energy settles at
  a linear function of its activity, so the setpoint error is (x - m)^2 + (y - m)^2 for a target m.
  Then Sp(x, y) - Sp(A/2, A/2) = (x - y)^2 / 2:
  - it is convex with its minimum at the duplicate, so it pulls toward equal shares;
  - the target, and so the setpoint s, cancels: s sets the layer's overall activity, not the split;
  - fire and shut-off clip energy to [-2, 2], which caps the cost of separating at 8 per token for
    every s (laws 7-8).
- **Per-unit KL with a spare unit (laws 9-15),** d = 1/4. When a freed unit has nothing new to carry
  (an overcomplete layer) it falls silent. The per-unit KL prefers keeping the duplicate for
  features firing at q = 1/2 and prefers separating at q = 3/4. The crossover q* lies in
  (1/2, 2/3). So the per-unit KL, like the setpoint, keeps spare units busy.

**What training does instead ([results](../../docs/results/2026-12-08-setpoint-vs-kl.md)).** The
laws compare two end states, duplicate vs one unit silent. In the sim a pair does not separate by
one unit dying. Both units stay on at nearly equal activity (|alpha - 1/2| <= 0.05, both active)
and stop carrying the same thing (correlation falls below 0.9). That route is the one the setpoint
favours, because it keeps both units alive and lets the task gradient tell them apart. The
setpoint alone, with no KL, removes every planted duplicate (0 of 40 left vs 14 of 40 with no
prior and 4 of 40 with the KL alone) and recovers more features (15.7 of 16 vs 13.4 with the KL
alone). It never raised the duplicate share in any configuration tested, including 96 units for
16 features.

**The viable bound is a collapse bound, not a duplicate bound.** In the tested range the setpoint
helps until it overwhelms the task: the code collapses (recovered features drop, reconstruction
goes to the data's variance) at reactivity x tokens per step ~ 0.3-0.6. That scales as 1/T (checked
at T = 64, 256, 1024), barely with the number of units (24-96), and not at all with decay / cost
(drive / 10 to drive / 160): energy sits clipped, so the gain c/delta that the linear model
predicted does not enter.
