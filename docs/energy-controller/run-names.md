# Run names (track A, Minecraft)

What each run name means. Every live run is 2 h of GameScaling-0.8B playing Minecraft on the sandbox, with a
learner training its LoRA adapters alongside; `_n2`, `_n3`, ... are repeats of the same configuration (seeds).
Each line gives the change from the run it is built on. Data: `~/runs/t_<name>/` on the sandbox.

## Lineage

| name | built on | what changed | status |
|---|---|---|---|
| A1 | - | reward = predictive information (how much the past state *and action* say about the next frames) | dropped (the policy collapsed) |
| A1-act | A1 | the past is the state only, no action | dropped (collapsed onto the pause menu) |
| B1 | - | reward = energy + episodic novelty (new screens); a predictor (the tether) learns the next frame from the model's own columns | superseded by B1c |
| **B1c** | B1 | the predictor's learning rate 1e-3 -> 1e-4 (the fix for B1's predictor) | kept, 3 seeds |
| B2 | B1c | the energy reward = distance of the energy reading from its setpoint | |
| B3 | B2 | interoception (the energy reading written into the actor's context) + a critic | |
| R1 | B3 | without the critic | |
| **R2** | B3 | without interoception (= B2 + critic) | 4 seeds; the base of the new defaults |
| R2e | R2 | the energy reading given to the critic only | |
| **N1** | R2 | the 2026-12-08 defaults: setpoint 0.03 per token, both KLs 0.05, wake 1e-2, step meter. The control for AQ and ON | 3 seeds |
| **AQ** | N1 | action-aware prediction: query slots in the actor's text predict the next frame *after* the action is chosen (k = 2) | 3 seeds |
| AQP | AQ | + a critic head for the predictor's skill | 2 seeds |
| **ON** | N1 | online learning: the learner trains only on the newest play and sends its adapters to the actor every step (offline runs train on windows from the whole replay) | 2 seeds |
| **ONW** | ON | + weight return: the actor sends the weights it actually played (fp16-rounded) back, and the learner trains on those | 1 seed |

Other single-flag arms on the N1 defaults (G2/G3, two seeds each): KLoff / KLpop / KLunit (which energy KLs are on),
SP01 / SP10 (setpoint 0.01 / 0.1 per token), TR07 (step trust 0.07), WK0 (wake gradient off), D16 / D66 (energy dose
16 / 66 instead of 33), UW (tether weighted uniformly), CRe (energy reading to the critic only). U1, W1, W2 are
older B1c variants (uniform tether weighting; a code-layout check; a longer actor context).

## Smoke tests (15 min, checks of new code, not compared for behaviour)

| name | what it tests |
|---|---|
| ONs, ON2s | the online sync (v1, v2) |
| ONWs | online + weight return |
| ONCs | + continuous merging in the actor (reverted: slower) |
| PTs, PTs2, PTs3 | the per-turn learner (one update per turn); PTs3 = each turn forwarded once (held graph), OOM from a leak |
| PTAQs | the per-turn held-graph learner on the AQ configuration, OOM from the same leak |
| PTs4, PTAQs2 | PTs3 and PTAQs again with the leak fixed (PTAQs2: the actor ran out of memory on the 2060) |
| PTs5, PTAQs3 | + the tether's unit pooled over the window's transitions, actor memory logged (PTAQs3: the actor ran out of memory again, on a full-vocab logits transient) |
| PTAQs4 | PTAQs3 with the actor computing logits for the last position only (passed; per-turn is now the default) |
