# Merge plan: research/energy-controller (PR #8)

The checklist for merging this branch. Delete this file before the merge: a merged
branch needs no merge plan. Agreed with the user on 2026-12-06, from the PR review
comments of 2026-12-04 and the review notes of 2026-12-01 (comment numbers are the
inline comments in file order). Work after the merge is in
[TODO_intrinsic_rl.md](TODO_intrinsic_rl.md).

Status per scenario: **todo**, **doing**, **done** (with the commit).

## Merge-blocking

```gherkin
Feature: One merge plan, and a separate intrinsic-RL todo                  # user message, comment 1
  Scenario: The review file becomes the plan for merging the branch          # done
    Given docs/energy-controller/review-2026-12-01.md held the review notes, nested
    When it is moved to MERGE_PLAN.md at the repo root (its detail to TODO_intrinsic_rl.md)
    Then it lists these features with a status per scenario
    And it is the checklist for merging research/energy-controller
  Scenario: Intrinsic RL gets its own todo                                   # done
    Given TODO.md's track A section mixes many experiment lines
    When it is split into TODO_intrinsic_rl.md
    Then that file holds: input prediction for curiosity, energy, controllers,
         ways energy trains the actor, critics, training methods (reLoRA vs others,
         incl. sili's S*A*B Hadamard + lora_2, whether annealing is needed), evaluation methods
    And it holds what was already tested or done, and what is mostly proven good to keep on the model
    And TODO.md links to it

Feature: Repository layout                                                  # comments 8,9,13-15,17-20,24-31,33,35,39,42
  Scenario: Probes live in tools/probes/                                     # done
    When recurrence, repertoire, world_model, coverage, self_critic, spectrum,
         thought_influence, empowerment_check, noise_floor and randinit_report move to tools/probes/
    Then every import and script path that names them is updated and the tests pass
  Scenario: Finished or superseded things go to history/                     # done (trainer: 3-step replay identical to the old one)
    When fanin_active, fanin_consolidate, queue24e/25/25c/26, and the trainer's historical
         options (into history/examples/gamescaling_trainer_8de9fdc.py) move under history/
    Then the working trainer keeps only the options in current use
  Scenario: Machine setup is generic, not Bee-specific                       # done
    When tools/bee/50-agent-no-poweroff.rules -> tools/agent_safety/ (with the review comment as its header)
    And tools/bee/gpu-power-limits.service -> tools/gpu/p40-blower-fan-power-limit.service (P40 only)
    And tools/disk_no_park.sh -> tools/setup/hdd/
    And tools/lineage/plan_combos.py -> tools/lineage/planning/ (since 2026-12-20: history/tools/lineage/planning/plan_combos.py)
    Then no file or folder name refers to Bee
  Scenario: The library folder gets sub-packages                             # done
    Given sili_quartz/ is one flat list of modules
    When it is split into the sub-packages energy/, rl/, streaming/, utils/
    Then fast_decode.py and similar support libraries sit under utils/
  Scenario: Entry points are discoverable                                    # done
    Then README.md links history/tools/minecraft.py as the entry point for all tracks

Feature: Code changes                                                       # comments 10-13, 34
  Scenario: No chunked session KV                                            # doing: built, tests pass; training check W1 queued
    When session_turns is removed from GameScalingPolicy and the actor
    Then PPO log-probs are never taken across a rebuilt cache
    And the tests pass, and training results are within the noise floor of B1c or better
  Scenario: The attention window fills the GPU by default                    # doing: built, tests pass; training check W1 queued
    When window_tokens() falls back to decoder.max_len - sink
    Then kv_window / kv_turns still override it, and max_len is sized from the actor's GPU
         (the 2060, beside the game): --max-len auto = free memory minus a reserve (W2 checks speed
         and memory against W1's fixed 8192)
    And the tests pass, and training results are within the noise floor of B1c or better
  Scenario: Docstrings say what the code is                                  # done
    Then PipelinedExecutor's docstring notes it is the stand-in for something like SuperMimic (also a TODO item)
    And stream_state.py's docstring says it replays the actor's stream (probes and training), not training-only
  Scenario: Launch a copy of a chosen world                                  # done
    When history/tools/minecraft.py launch/session gets --world-template <name>
    Then a copy of that world (e.g. the user's test chamber) is started instead of World 1

Feature: Evaluation: one report                                             # comments 16, 22-24, 35-38, 41
  Scenario: Diversity also measured inside the model                         # done (tools/probes/layer_diversity_probe.py, --layers)
    When a probe measures each transformer block's mean output change between frames (all blocks, a graph)
    Then the report has a specific-layer diversity, not only pixel scenes,
         and that specific layer or layers can be chosen on method usage or script launch
  Scenario: One eval-and-report script                                       # doing: built, unit-tested, dry run OK; first real report queued
    When run_scorecard.py and scoreboard.py merge into tools/report.py
    Then after a group of runs it runs every applicable probe on every checkpoint
    And prints N/A without running a probe that does not apply (e.g. thought_influence without thoughts)
    And writes an MD with matplotlib figures and opens it in a browser
    And underlines results above the previous best by more than the noise floor,
        and italicises results above the worst by more than the noise floor
    And it shows a continuous estimate of the time left, in a terminal window opened on
        the training machine's screen, so the user can watch it
        (hours or days are fine; weeks or months mean the suite must be narrowed)
  Scenario: eval_node runs the suite                                         # doing: wired; checked with the first real report
    Then history/tools/lineage/eval_node.sh calls tools/report.py's probe suite, with the
         prediction / empowerment / curiosity probes for this work plus general-capability probes

Feature: Energy's KL prior and neuron separation                            # user, 2026-12-06
  Scenario: Check the KL claims with Bend                                    # done (bend_proofs/kl_duplicates)
    Given energy-based exploration won the curiosity tournament
    And energy's KL is meant to make neurons represent their own concepts (VAE-like)
    When population KL (ours) and per-unit rate KL are compared in Bend on duplicate neurons
    Then the laws show which duplicates each one penalizes and which neither can see
  Scenario: Turning it on goes into the intrinsic-RL todo, from those results  # done (TODO_intrinsic_rl.md)
    Then TODO_intrinsic_rl.md has: a differentiable KL in the scan energy (soft count), both
         kinds as arms (population, per-unit, both), the stochastic "duplicates die out"
         simulation, and the neuron-redundancy probe column
  Scenario: Per-unit KL in energy, on by default                             # done (d32b462; review 2026-12-08 turned it on)
    When the per-unit rate KL is added beside the population KL, with comments citing the proof
    Then both KLs default to PRECISION_DEFAULT in EnergyDynamics, NeuronEnergy and ScanEnergy (the trainer)
    And precision 0 / unit_precision 0 opt out, and the old behaviour is exactly that (tests)
```

## After the merge (in TODO_intrinsic_rl.md)

The evolution-selection and controller features. They are not merge-blocking; their
Gherkin is in [TODO_intrinsic_rl.md](TODO_intrinsic_rl.md#after-the-merge-agreed-gherkin).

## Review items from 2026-12-01 and where they went

| item | where it is now |
|---|---|
| 1. Energy setpoint distance as the reward, interoception, critic, curves | built; findings in [3-results.md](docs/energy-controller/3-results.md); next steps in TODO_intrinsic_rl.md (critic, reward shape) |
| 3. `--split-layers` | built and tested (B4: worse); in history once the layout moves |
| 4. What a learned critic costs | TODO_intrinsic_rl.md (critics) |
| 5b. Controllers set the dose from engagement | TODO_intrinsic_rl.md (after the merge: controllers) |
| 5. Low-lr learnability (A10) | done; see 3-results.md; kept at the policy's rate for long runs (user) |
| 6. First live run idle | fixed (robot_network PR #7) |
| 7-10. Offline/online naming, raw norm, comments, InputTether docstring | done |
| 10b. Prediction read before the action | TODO_intrinsic_rl.md (input prediction), the next tournament arm |
| 11-13. History folder, unproven marks, comment style | done; layout feature above finishes it |
| 14. sili optimizer state (RowNormBand vs importance) | TODO_intrinsic_rl.md (training methods), with merging the two learning rates in RMSprop |
| 15. robonet failsafe off, priorities | done (robot_network PR #6, #7 merged) |
