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
| R5 | B3 | energy's own setpoint correction off inside the energy dynamics (reactivity 0); keeps the setpoint reward and the reading | |
| **N1** | R2 | the 2026-12-08 defaults: setpoint 0.03 per token, both KLs 0.05, wake 1e-2, step meter. The control for AQ and ON | 3 seeds |
| **AQ** | N1 | action-aware prediction: query slots in the actor's text predict the next frame *after* the action is chosen (k = 2) | 3 seeds |
| AQP | AQ | + a critic head for the predictor's skill | 2 seeds |
| **ON** | N1 | online learning: the learner trains only on the newest play and sends its adapters to the actor every step (offline runs train on windows from the whole replay) | 2 seeds |
| **ONW** | ON | + weight return: the actor sends the weights it actually played (fp16-rounded) back, and the learner trains on those | 1 seed |

## Combination round (2026-12-11, after the robonet video fix)

Earlier runs played on video that robonet delivered up to 15-25 s late (a GIL stall in its receiver,
SimLeek/robot_network#8); their internal and long-term results stand, their exact actions may not. This
round combines the pieces kept so far, leaving each out once, 2 seeds each. The longer actor context and
online sync do not fit the 2060 together with the game (two smokes ran the actor out of memory: online
sync alone already peaks near the card's limit at the 8192 context), so the context is tested in place
of online.

| name | what it is |
|---|---|
| CMB | N1 defaults (setpoint + critic on the hidden state, reactivity, KLs, wake, step meter, change-weighted tether) + AQ + mouse-button debounce (`--button-release-steps 2`) + online per-turn learning with LoRA sync and weight return, fixed 8192-token actor context |
| CMB_noAQ | CMB without action-aware prediction |
| CMB_noDeb | CMB without the debounce |
| CMB_noOn | CMB trained offline (window replay, no sync) |
| CMB_ctx | CMB_noOn with the auto (longer) actor context |
| CMBs2, CMBctxs | 15-min smokes of CMB and CMB_ctx; CMBs (twice) = the first CMB with auto context + online, actor OOM |

Other single-flag arms on the N1 defaults (G2/G3, two seeds each): KLoff / KLpop / KLunit (which energy KLs are on),
SP01 / SP10 (setpoint 0.01 / 0.1 per token), TR07 (step trust 0.07), WK0 (wake gradient off), D16 / D66 (energy dose
16 / 66 instead of 33), UW (tether weighted uniformly), CRe (energy reading to the critic only). U1, W1, W2 are
older B1c variants: U1 weights the tether uniformly over patches; W1 is B1c rerun after the code-layout
refactor (a check that results did not change); W2 is W1 with the actor's attention window sized to what fits
on the 2060 (`--max-len auto`, a longer actor context).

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

## Report columns (tools/report.py)

| column | measures |
|---|---|
| effective scenes | exp(entropy of time spent per pixel-scene cluster); ~1 = one screen |
| skill own | own replay, one event per scene: 1 - predictor error / copy error (> 0 beats copy) |
| coverage | max(skill own, 0) x effective scenes |
| held-out all / top | fixed events from one reference run: R^2 of the depth columns for the next frame / on the biggest changes, 1 - column error / copy error |
| layer change / diversity | middle-third blocks: relative output change between frames / effective number of directions the frames span |
| critic head corr | a value head on the hidden state vs the upcoming energy distance (Spearman, held out) |
| eff. rank | effective rank of the LoRA weight change, mean over matrices |
| state-frame corr | the DeltaNet state's change per decision vs the frame's change; ~0 = state ignores input |
| distinct actions | distinct actions of 60 sampled (15 states x 4), energy off |
| energy last | mean energy drive, last fifth; units differ by family (share ~0.03, per-call setpoint ~0.8, per-token ~1.3) |
| menu share, first→last | share of frames with the HUD hidden (any menu or death screen); first vs last fifth |
| flashes/min, inv / pause, E presses/min | menu open-and-close between play frames; split by key; inventory key presses |
| scroll / mouse | last 30 min: share of actions that scroll / median mouse move (px) |
