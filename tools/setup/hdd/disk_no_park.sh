#!/bin/bash
# Stop aggressive head parking on spinning disks (APM 254), now and at every boot.
#
# Laptop drives default to APM 128: the heads park after a few seconds idle and
# unpark on the next write. A run (frames every 0.6 s, logs, checkpoints) and the
# planned HDD hippocampus write in small bursts all day, so the drive loads and
# unloads its heads constantly. The training machine's ST2000LM007 reached 617,787 load cycles
# (rated ~600k) before a device fault on 2026-12-01. APM 254 keeps the heads
# loaded (no spin-down), at a few watts more.
#
#   sudo bash tools/setup/hdd/disk_no_park.sh          apply to every rotational disk + install the udev rule
#   sudo bash tools/setup/hdd/disk_no_park.sh --undo   remove the rule and go back to APM 128
set -euo pipefail
RULE=/etc/udev/rules.d/69-disk-no-park.rules
command -v hdparm >/dev/null || { echo "install hdparm first (pacman -S hdparm / apt install hdparm)"; exit 1; }
level=254
if [ "${1:-}" = "--undo" ]; then
  rm -f "$RULE"
  level=128
else
  echo 'ACTION=="add|change", KERNEL=="sd[a-z]", ATTR{queue/rotational}=="1", RUN+="/usr/bin/hdparm -B 254 /dev/%k"' > "$RULE"
fi
udevadm control --reload
for d in /sys/block/sd?; do
  [ "$(cat "$d/queue/rotational")" = 1 ] || continue
  hdparm -B $level "/dev/${d##*/}" | grep APM_level || true
done
