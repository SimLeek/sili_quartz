#!/bin/bash
# Queues the 2026-12-08 run plan (TODO_intrinsic_rl.md, "Run plan"). Snapshot 4067900.
set -e
SHA=4067900
Q="$HOME/venv_quartz/bin/python $HOME/sili_quartz_diag/tools/run_queue.py --queue $HOME/runs/queue.json"
BASE="--health=pr --grammar --w-rep=0 --actor-dose=0 --reward=energy,episodic --energy-reward setpoint --setpoint-weights middle --critic --tether=tokens --tether-chunks=1 --freeze-visual --energy-io --energy-io-side in --lr-tether 1e-4 --tether-precond shared"
RPT=". ~/venv_quartz/bin/activate; export PYTHONPATH=\$PWD CUDA_DEVICE_ORDER=PCI_BUS_ID; python tools/report.py"
o=310
add() { $Q add "$@"; }
# G0: the report on the existing repeats and unread runs (merge-blocking), last checkpoints
add --id RPT_G0 --order $o --gpus P40 --cwd ~/sili_quartz_$SHA --note "report: noise floor (B1c x3, R2 x4) + U1 W1 W2 R2e R5, last checkpoints" \
  --cmd "$RPT B1c B1c_n2 B1c_n3 R2 R2_n2 R2_n3 R2_n4 U1 W1 W2 R2e R5 --last-only --no-open --gpu P40"
prev=DEF_smoke
live() {  # TAG DOSE NOTE EXTRA
  o=$(python3 -c "print(round($o+0.01,2))")
  add --id L_$1 --order $o --gpus P40,2060 --cwd ~/runs --after $prev --note "$3" \
    --cmd "bash ~/runs/train_session3.sh $SHA A1 $2 $1 7200 \"$BASE $4\" \"--grammar\""
  prev=L_$1
}
# G1: new defaults (setpoint 0.03/token, both KLs 0.05, wake 1e-2, meter) on R2's configuration
for t in N1 N1_n2 N1_n3; do live $t fixed:33 "G1 new defaults on R2's config" ""; done
# G2: energy arms, two seeds each (seed 1 of every arm first, then seed 2)
for s in "" _n2; do
  live KLoff$s fixed:33 "G2 KL off (setpoint only)" "--energy-precision 0"
  live KLpop$s fixed:33 "G2 population KL only" "--energy-unit-precision 0"
  live KLunit$s fixed:33 "G2 per-unit KL only" "--energy-precision 0 --energy-unit-precision 0.05"
  live SP01$s fixed:33 "G2 setpoint 0.01/token" "--energy-reactivity 0.01"
  live SP10$s fixed:33 "G2 setpoint 0.1/token" "--energy-reactivity 0.1"
  live TR07$s fixed:33 "G2 step trust 0.07" "--step-trust 0.07"
  live WK0$s fixed:33 "G2 wake gradient off" "--energy-wake 0"
  live D16$s fixed:16 "G2 dose fixed:16" ""
  live D66$s fixed:66 "G2 dose fixed:66" ""
done
# G3: predictor / critic arms on the new defaults, two seeds
for s in "" _n2; do
  live UW$s fixed:33 "G3 uniform tether weighting (U1 on new defaults)" "--tether-weight uniform"
  live CRe$s fixed:33 "G3 energy reading to the critic only (R2e on new defaults)" "--critic-reads energy"
done
# final reports: the new runs (last checkpoints), then every checkpoint of G0's runs
o=$(python3 -c "print(round($o+0.01,2))")
NEW="N1 N1_n2 N1_n3 KLoff KLoff_n2 KLpop KLpop_n2 KLunit KLunit_n2 SP01 SP01_n2 SP10 SP10_n2 TR07 TR07_n2 WK0 WK0_n2 D16 D16_n2 D66 D66_n2 UW UW_n2 CRe CRe_n2"
add --id RPT_G123 --order $o --gpus P40 --cwd ~/sili_quartz_$SHA --after $prev --note "report: G1-G3 (new defaults and arms) with R2 x4 as reference, last checkpoints" \
  --cmd "$RPT $NEW R2 R2_n2 R2_n3 R2_n4 --last-only --no-open --gpu P40"
o=$(python3 -c "print(round($o+0.01,2))")
add --id RPT_G0_all --order $o --gpus P40 --cwd ~/sili_quartz_$SHA --after RPT_G123 --note "report: G0 runs, every checkpoint (curves)" \
  --cmd "$RPT B1c B1c_n2 B1c_n3 R2 R2_n2 R2_n3 R2_n4 U1 W1 W2 R2e R5 --no-open --gpu P40"
