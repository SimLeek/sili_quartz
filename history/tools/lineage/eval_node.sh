#!/bin/bash
# Evaluate one lineage node after its session: scorecard vs the root (Root_g), repertoire and recurrence probes on its
# last checkpoint, then tools/report.py's probe suite. Writes ~/runs/eval/<TAG>_*.jsonl and ~/runs/report/. usage: eval_node.sh TAG
T=$1; R=~/runs; E=$R/eval
[ -s $R/t_$T/actor.jsonl ] || { echo "EVAL_SKIP $T (no run)"; exit 0; }
rm -f $E/${T}_scorecard.jsonl $E/${T}_repertoire.jsonl
python3 ~/sq_dev/tools/run_scorecard.py --ref $R/t_Root_g --minutes 10 --out $E/${T}_scorecard.jsonl $R/t_$T > /dev/null 2>&1
CK=$(ls $R/t_$T/checkpoints/step_*.pt 2>/dev/null | tail -n 1)
if [ -n "$CK" ]; then
  cd ~/sq_dev && . ~/venv_quartz/bin/activate
  export PYTHONPATH=$PWD CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
  # thinking nodes are probed as they play (THINK=<words>); PARENT=<tag>: the recurrence probe compares node, parent, base
  PA=""; [ -n "$THINK" ] && PA="--think-tokens $THINK"
  timeout 3600 python tools/probes/repertoire_probe.py --set world_A2b:$R/t_A2b:0:10 --set world_A2g:$R/t_A2g:0:10 --states 15 --k 4 $PA --out $E/${T}_repertoire.jsonl $CK > $E/${T}_probe.log 2>&1
  PCK=""; [ -n "$PARENT" ] && PCK=$(ls $R/t_$PARENT/checkpoints/step_*.pt 2>/dev/null | tail -n 1)
  rm -f $E/${T}_recurrence.jsonl
  timeout 3600 python tools/probes/recurrence_probe.py --run $R/t_$T --points 8 ${KVT:+--kv-turns $KVT} --out $E/${T}_recurrence.jsonl $CK $PCK base >> $E/${T}_probe.log 2>&1
fi
# the report's probe suite on the node's last checkpoint (prediction / curiosity: coverage, held-out
# prediction, per-layer diversity, the critic; general: scorecard, repertoire, recurrence, spectrum);
# results are kept per checkpoint in ~/runs/report/results, so later reports reuse them
cd ~/sq_dev && . ~/venv_quartz/bin/activate && PYTHONPATH=$PWD timeout 7200 python tools/report.py $T --last-only --no-open \
  --probes coverage,held_out,layer_diversity,self_critic,spectrum >> $E/${T}_probe.log 2>&1
echo "EVAL_DONE $T"
