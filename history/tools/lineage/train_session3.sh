#!/bin/bash
# One training session: world reset, actor (2060) with replay/sync/energy, trainer (P40) for ARM.
# usage: train_session3.sh COMMIT ARM DOSE TAG [SECS] [TRAINER_EXTRA] [ACTOR_EXTRA]
C=$1; ARM=$2; DOSE=$3; TAG=$4; SECS=${5:-7200}; TX=${6:-}; AX=${7:-}
NAME=t_${TAG}; R=~/runs/$NAME; T0=$(date +%s)
mkdir -p $R
# The agent plays this desktop and has reached the logout dialog and pressed Reboot (2026-12-07,
# after Shut down on 2026-11-29). polkit 127 still grants org.freedesktop.login1.reboot to the
# active desktop session despite tools/agent_safety/50-agent-no-poweroff.rules (checked with
# pkcheck: power-off, halt, suspend denied; reboot granted even by an exact-match deny rule), but it
# denies *-ignore-inhibit. So a root-held block inhibitor for the whole session stops reboot,
# power-off and sleep from the desktop. Root (sudo reboot) can still override it.
sudo -n systemd-inhibit --what=shutdown:sleep:handle-power-key:handle-suspend-key:handle-hibernate-key:handle-reboot-key \
  --mode=block --who="training session $NAME" --why="the agent plays this desktop" sleep $(( SECS + 3600 )) \
  < /dev/null > /dev/null 2>&1 &
INH=$!
trap 'kill $INH 2>/dev/null' EXIT
bash ~/runs/sandbox_mode.sh session >> $R/sandbox_mode.log 2>&1
RUN=$NAME EXTRA="--replay-dir $R/replay --sync-dir $R/sync --energy --dose-file $R/dose.json $AX" bash ~/runs/a0_launch.sh $C $SECS
until [ -s $R/actor.jsonl ] || ! kill -0 $(cat $R/guard.pid) 2>/dev/null; do sleep 5; done
# the game must be up: if the launch failed, nothing here can train (the agent would play the desktop).
# A prerequisite of the whole batch is missing: stop this session, pause the queue (the runner starts
# nothing until ~/runs/queue.pause is removed), show why on the screen, and exit 75 so the queue
# puts this job back to pending (tools/run_queue.py REQUEUE).
if ! python3 -c "import json,sys; s=json.load(open('$R/reset.json')); sys.exit(0 if s.get('running') and s.get('in_world') else 1)" 2>/dev/null; then
  pkill -f "[g]amescaling_actor.py .*$R/" 2>/dev/null; kill $(cat $R/guard.pid) 2>/dev/null
  kill $(cat ~/robonet_logs/mc_watch.pid) $(cat $R/stats.pid) $(cat $R/screen.pid) 2>/dev/null
  MSG="$(date '+%Y-%m-%d %H:%M %Z') $NAME: the game did not start ($R/reset.json: $(cat $R/reset.json 2>/dev/null | cut -c1-200)). The queue is paused. Fix the game, then: rm ~/runs/queue.pause"
  echo "$MSG" > ~/runs/queue.pause
  echo "PAUSED: $MSG"
  export DISPLAY=:0 XAUTHORITY=/run/user/1000/lyxauth
  notify-send -u critical "Training queue paused" "$MSG" 2>/dev/null
  PMSG="$MSG" setsid xterm -geometry 110x12 -fa Monospace -fs 14 -bg '#5a1d1d' -fg white -T "Training queue paused" \
    -e bash -c 'echo; echo "  TRAINING QUEUE PAUSED"; echo; echo "$PMSG" | fold -s -w 100 | sed "s/^/  /"; echo; read -p "  Enter closes this window (the queue stays paused until the file is removed) "' \
    < /dev/null > /dev/null 2>&1 &
  exit 75
fi
cd ~/sili_quartz_$C && . ~/venv_quartz/bin/activate
export PYTHONPATH=$PWD PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
setsid nohup bash tools/gpu_guard.sh --gpu P40 --max-temp 80 --log $R/trainer_temp.csv -- \
  python examples/gamescaling_trainer.py --run $R --arm "$ARM" --dose "$DOSE" --seconds $SECS $TX \
  > $R/trainer.out 2>&1 < /dev/null &
echo $! > $R/trainer_guard.pid
P=$(cat $R/guard.pid); while kill -0 $P 2>/dev/null; do sleep 30; done
kill $(cat $R/trainer_guard.pid) 2>/dev/null; sleep 10; pkill -f "^python examples/gamescaling_trainer.py --run $R " 2>/dev/null
kill $(cat $R/stats.pid) $(cat $R/screen.pid) 2>/dev/null
cp ~/.local/share/PrismLauncher/instances/1.20.1/minecraft/saves/"World 1"/stats/*.json $R/final_stats.json
cp ~/robonet_logs/mc_watch.log $R/mc_watch.log 2>/dev/null; cp ~/.local/share/PrismLauncher/instances/1.20.1/minecraft/logs/latest.log $R/game_latest.log 2>/dev/null
rm -rf $R/sync
# the game only runs during sessions: stop the watcher and close it (probes and evals do not need it)
kill $(cat ~/robonet_logs/mc_watch.pid) 2>/dev/null; sleep 1
~/claude_code/robot_network/venv/bin/python ~/robonet_logs/minecraft.py stop >/dev/null 2>&1
# A session that ended well short of SECS (the actor crashed, or the game hung and was killed) has
# no checkpoints worth probing: exit 3 so the queue marks it failed and holds its probes and evals.
EL=$(( $(date +%s) - T0 ))
if [ $EL -lt $(( SECS * 9 / 10 )) ]; then
  WHY=$(grep -h -m1 -E "Error|hang:" $R/actor.log $R/mc_watch.log 2>/dev/null | head -1 | cut -c1-200)
  echo "SESSION_SHORT $NAME: ${EL}s of $SECS. ${WHY:-no error found in actor.log or mc_watch.log}"
  exit 3
fi
echo SESSION_DONE $NAME
