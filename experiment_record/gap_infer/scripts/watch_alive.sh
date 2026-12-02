#!/bin/bash
# Silent while the cross-eval log keeps growing. Wake on death or a stall.
LOG=/mnt/data/LuSNAR_Seg/official_split_compare/gap_infer/logs/cross_eval.log
PID=$(ps -u cui -o pid=,cmd= | awk '/gap_infer\/scripts\/queue.sh/ && !/awk/ {print $1; exit}')
if [[ -z "${PID:-}" ]]; then
  echo "FAILED: queue.sh is not running"
  exit 1
fi
echo "watch pid=$PID" >> "${LOG}.alive" 
while true; do
  sleep 30
  if ! ps -p "$PID" >/dev/null 2>&1; then
    if grep -a -q '^DONE:' "$LOG"; then
      echo "DONE: queue $PID exited after DONE"
      exit 0
    fi
    echo "FAILED: queue $PID exited without DONE"
    tail -n 30 "$LOG" | tr '\n' ' '
    echo
    exit 1
  fi
  if [[ -f "$LOG" ]]; then
    age=$(( $(date +%s) - $(stat -c %Y "$LOG") ))
    if (( age > 900 )); then
      echo "ACTION_REQUIRED: cross-eval log silent for ${age}s pid=$PID"
      sleep 900
    fi
  fi
done
