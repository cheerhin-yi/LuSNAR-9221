#!/bin/bash
# Wake only on attribution scores, sanity checks, and terminal lines.
LOG=/mnt/data/LuSNAR_Seg/official_split_compare/gap_infer/logs/cross_eval.log
for _ in $(seq 1 60); do
  [[ -f "$LOG" ]] && break
  sleep 1
done
[[ -f "$LOG" ]] || { echo "FAILED: cross_eval log missing"; exit 1; }
tail -n +1 -F "$LOG" | grep -a --line-buffered -E '^(SCORE |SANITY |FAILED:|DONE:|FAMILY_DONE )'
