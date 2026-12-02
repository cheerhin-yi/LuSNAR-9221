#!/usr/bin/env bash
# Dev-holdout training (stable-tier protocol addendum §5-6, user-authorized 2026-11-21):
#   dev train = Moon_1/2/4/8/9 (7449), holdout val = Moon_6 (1102, external eval only).
# Arms: A(V_B1C base), A0(stock ref), M_ROW, M_BLV, M_ROW_BLV. Seeds 42/43/44.
# ALL outputs live under official_split_compare/dev_holdout/ — never touch the
# competition line, paper_split lists/smoke, or Moon_3/5/7 in any way.
#
# Env: ARM (recipe), SEED, WORKERS (default 12, hard max 12 per postmortem), ITERS.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
DEV="$ROOT/official_split_compare/dev_holdout"
ARM=${ARM:?set ARM to recipe, e.g. V_B1C}
SEED=${SEED:-42}
WORKERS=${WORKERS:-12}
ITERS=${ITERS:-20000}
RUN=train_${ARM}_20k_dev_moon6_s${SEED}
PY=$HOME/miniconda3/envs/lusnar/bin/python
PORT=${PORT:-29671}
LOG="$DEV/logs/${RUN}_$(date +%Y%m%d_%H%M%S).log"

if [ "$WORKERS" -gt 12 ]; then echo "REFUSE: workers>12 (postmortem limit)"; exit 5; fi

if pgrep -f 'lusnar_row_blv_ddp' >/dev/null; then
  echo "REFUSE: another lusnar_row_blv_ddp run active" | tee -a "$LOG"; exit 4
fi
if [ -e "$DEV/work_dirs/$RUN" ] && [ -n "$(ls -A "$DEV/work_dirs/$RUN" 2>/dev/null)" ]; then
  echo "REFUSE: $DEV/work_dirs/$RUN exists (use RESUME=... to continue)" | tee -a "$LOG"; exit 8
fi

export PYTHONPATH="$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true
cd "$ROOT" || exit 90
mkdir -p "$DEV/logs"

log() { echo "=== $* $(date '+%F %T') ===" | tee -a "$LOG"; }

log "dev-holdout start run=$RUN arm=$ARM seed=$SEED iters=$ITERS workers=$WORKERS"
"$PY" -u -m torch.distributed.run --nproc_per_node=2 \
  --master_addr 127.0.0.1 --master_port "$PORT" \
  tools/portable/lusnar_row_blv_ddp.py \
  --recipe "$ARM" --run-name "$RUN" --seed "$SEED" \
  --iters "$ITERS" --batch 48 --workers "$WORKERS" --amp bf16 --crop 512 --lr 6e-5 \
  --val-every 1000 --log-every 50 --no-val \
  --train-scenes "1,2,4,8,9" \
  --project-root "$DEV" --data-root "$ROOT/official_split_compare/data" \
  --list-dir "$DEV/lists" --train-subdir train \
  --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
  >>"$LOG" 2>&1 < /dev/null
rc=$?
log "dev-holdout end run=$RUN exit=$rc"
echo "$rc" > "$DEV/logs/${RUN}.exitcode"
exit "$rc"
