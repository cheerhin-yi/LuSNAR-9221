#!/usr/bin/env bash
# Wait for the paper-split training to finish, then run the one-shot paper eval.
# Training is launched separately by train_paper_split.sh; this watcher only reacts
# to its exit-code file and never re-runs training.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
RUN=train_ROW_BLV_20k_paper_split
PY=$HOME/miniconda3/envs/lusnar/bin/python
EXIT="$PAPER/logs/${RUN}.exitcode"
ELOG="$PAPER/logs/eval_paper_split_$(date +%Y%m%d_%H%M%S).log"

while [ ! -f "$EXIT" ]; do sleep 60; done
rc=$(cat "$EXIT")
if [ "$rc" != "0" ]; then
  echo "=== training failed rc=$rc $(date '+%F %T') ===" | tee -a "$ELOG"
  exit "$rc"
fi

echo "=== training ok, eval start $(date '+%F %T') ===" | tee -a "$ELOG"
"$PY" "$PAPER/scripts/eval_paper_split.py" \
  --checkpoint "$PAPER/work_dirs/$RUN/last.pth" \
  --out-dir "$PAPER/results/paper_split_eval" \
  --data-root "$PAPER/data" \
  --project-root "$ROOT" \
  --gpus 2 >>"$ELOG" 2>&1
erc=$?
echo "=== eval end rc=$erc $(date '+%F %T') ===" | tee -a "$ELOG"
if [ "$erc" = "0" ]; then
  cp "$PAPER/results/paper_split_eval/paper_report.md" "$PAPER/results/paper_report.md"
fi
exit "$erc"
