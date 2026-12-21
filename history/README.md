# history

Code that no longer runs in this repo's current work, kept searchable: check it, with the research,
before building a mechanism or starting a tournament. Paths mirror where each file
used to live (`history/tools/probes/x.py` was `tools/probes/x.py`). Nothing here is tested or
importable as installed; check out the commit a result names to rerun it.

| path | what it was |
|---|---|
| `examples/proven/loop_test.py` | energy dose controllers on a small LM: the loop test (P-1); needs `examples/model_collapse.py` |
| `tools/minecraft.py`, `tests/test_minecraft_tools.py`, `tools/lineage/` (incl. `train_session3.sh`) | launching, resetting and watching Minecraft; one training session; the track A lineage (scorecards, selection, sweeps, queues) |
| `tools/reinit_layers.py`, `tools/scramble_keys.py`, `tools/probes/randinit_report.py`, `tools/probes/noise_floor.py` | random-init checks and the lineage noise floor |
| `tools/probes/trap_ranking.py`, `trap_ranking2.py` | empowerment estimators ranked on Minecraft trap states |
| `tools/probes/self_critic_probe.py` | the model as its own energy critic |
| `tools/energy_calibrate.py` | per-site energy calibration and per-neuron rates measured on the pretrained base model (moved 2026-12-20: new work uses the activation mean and self-set setpoints, not a reference model; the existing calibration and rates files still run the current actor and trainer) |
| `examples/gamescaling_trainer_2026-12-20.py`, `examples/gamescaling_actor_2026-12-20.py` | the trainer and actor with every option before they were cut to the ENL33FN / EFX_ctl setup (window replay, MI arms, other rewards, critics and drive signals; random, slow and merged-weight-sync actors, thoughts, interoception, output energy, tonic drive, mouse twitches, the simulated death screen) |
| `examples/gamescaling_trainer_8de9fdc.py` | the trainer with every tether and reward option before 524b5ac |
| `sili_quartz/history/` | predictive information (the MI arms) and the global tethers |
| `sili_quartz/rl/empowerment.py` | state empowerment through the input tether |
| `sili_quartz/streaming/sim_screen.py` (+ test) | a simulated Minecraft death screen in place of robonet |
| `sili_quartz/rl/actor_objective_2026-12-20.py`, `continual_2026-12-20.py`, `tests/test_actor_objective_2026-12-20.py` | the full modules before the retired parts were cut: output energy, output tether, Clip-Cov / KL-Cov, RND, input-share band, boredom, the row-norm band |
| `examples/mi_estimator_bench*.py`, `examples/train_memory_breakdown.py`, `tools/fanin_*.py`, `tools/lineage/queue2*.sh`, `tools/probes/trap_ranking2.py` | earlier retired scripts |
