#!/bin/bash
# Intention carriers (queue 26): the passing drives (svd_select.py --min-healthy 0.8: the overall winner / PC1,
# rnd_int / PC3; plus the runner-up curio) x {thoughts, recurrent state, state + long KV, thoughts + state + long KV}.
# A 15-min smoke with every carrier on gates the queue. Logs to arms_queue3.log; prints QUEUE26_DONE.
C=9921d46
R=~/runs
L=$R/arms_queue3.log
done_tag() { grep -q "^EVAL_DONE $1\$" $L; }
W=$(grep "^WINNER" $L | tail -n 1 | awk '{print $2}')
NODES="$W rnd_int Tin3_et_curio"
THINK=4; SNAP="--stream-snapshot-every 30 --stream-keep 25"; KV="--kv-turns 20"
carrier() {  # name -> "trainer extra|actor extra|think|kv turns"
  case $1 in
    cT)   echo "|--think-tokens $THINK|$THINK|5" ;;
    cS)   echo "--stream-state|$SNAP||5" ;;
    cSK)  echo "--stream-state|$SNAP $KV||20" ;;
    cTSK) echo "--stream-state|--think-tokens $THINK $SNAP $KV|$THINK|20" ;;
  esac
}
run_node() {  # parent carrier secs tag
  local P=$1 CA=$2 SECS=$3 TAG=$4
  F=$(python3 $R/flags_for.py $P); TX=${F%%|*}; AX=${F#*|}
  X=$(carrier $CA); CTX=${X%%|*}; X=${X#*|}; CAX=${X%%|*}; X=${X#*|}; TH=${X%%|*}; KVT=${X#*|}
  bash $R/train_session3.sh $C A1 fixed:33 $TAG $SECS "$TX $CTX" "$AX $CAX"
  THINK=$TH KVT=$KVT PARENT=$P bash $R/eval_node.sh $TAG
}
# smoke: every carrier on, the winner, 15 min
S=smoke26
if ! grep -q "^SMOKE26 ok" $L; then
  rm -rf $R/t_$S
  run_node $W cTSK 900 $S
  python3 - $R/t_$S <<'PY' >> $L
import json, sys, glob, os
r = sys.argv[1]
t = [json.loads(l) for l in open(f"{r}/trainer.jsonl")] if os.path.exists(f"{r}/trainer.jsonl") else []
a = [json.loads(l) for l in open(f"{r}/actor.jsonl")] if os.path.exists(f"{r}/actor.jsonl") else []
tb = "Traceback" in open(f"{r}/trainer.out").read() if os.path.exists(f"{r}/trainer.out") else True
ppo = [x for x in t if not x.get("warm") and x.get("ppo_turns")]
secs = sorted(x["seconds"] for x in a)
snaps = glob.glob(f"{r}/replay/stream_*.pt")
ok = bool(ppo) and any(x.get("think_turns") for x in ppo) and not tb and len(a) > 500 and snaps
print(f"SMOKE26 {'ok' if ok else 'FAIL'}: trainer steps {len(t)}, ppo steps {len(ppo)}, think turns "
      f"{sum(x.get('think_turns', 0) for x in ppo)}, think missed {sum(x.get('think_missed', 0) for x in t)}, "
      f"traceback {tb}, decisions {len(a)}, decision s median {secs[len(secs)//2] if secs else None} "
      f"p90 {secs[9*len(secs)//10] if secs else None}, stream snapshots kept {len(snaps)}")
PY
  grep -q "^SMOKE26 ok" $L || { echo "QUEUE26_STOPPED (smoke failed)" >> $L; bash $R/sandbox_mode.sh desktop >> $L 2>&1; exit 1; }
fi
for P in $NODES; do
  for CA in cT cS cSK cTSK; do
    TAG=${P}_${CA}
    done_tag $TAG && continue
    run_node $P $CA 7200 $TAG
  done
done
echo QUEUE26_DONE
bash $R/sandbox_mode.sh desktop >> $L 2>&1
