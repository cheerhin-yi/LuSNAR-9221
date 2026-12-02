#!/usr/bin/env bash
# Paper-split training (LuSNAR paper protocol): train Moon_1/2/4/6/8/9, test Moon_3/5/7.
# Same recipe as the competition deliverable: M_ROW_BLV (B2 + V_B1C + ROW + BLV),
# crop 512, 20k iters, batch 48/GPU, lr 6e-5, bf16, seed 42, --no-val.
#
# ISOLATION: every output lives under official_split_compare/. This run must never
# be used to pick the competition submission.
#
# Env overrides:
#   WORKERS=18   data-loader workers per GPU (tuned 2026-11-19 for CPU throughput)
#   ITERS=20000  training end iter; the segmented supervisor passes per-round endpoints
#   RESUME=...   checkpoint path to continue from (skips the empty-dir guard)
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
RUN=train_ROW_BLV_20k_paper_split
PY=$HOME/miniconda3/envs/lusnar/bin/python
PORT=29651
WORKERS=${WORKERS:-18}
ITERS=${ITERS:-20000}
RESUME=${RESUME:-}
LOG="$PAPER/logs/${RUN}_$(date +%Y%m%d_%H%M%S).log"

export PYTHONPATH="$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true
cd "$ROOT" || exit 90
mkdir -p "$PAPER/logs" "$PAPER/lists" "$PAPER/results"

log() { echo "=== $* $(date '+%F %T') ===" | tee -a "$LOG"; }

if pgrep -f 'lusnar_row_blv_ddp' >/dev/null; then
  log "REFUSE: another lusnar_row_blv_ddp training run is active"
  exit 4
fi
if [ -z "$RESUME" ] && [ -e "$PAPER/work_dirs/$RUN" ] && [ -n "$(ls -A "$PAPER/work_dirs/$RUN" 2>/dev/null)" ]; then
  log "REFUSE: $PAPER/work_dirs/$RUN exists and is not empty (set RESUME=... to continue)"
  exit 8
fi
if [ -n "$RESUME" ] && [ ! -f "$RESUME" ]; then
  log "REFUSE: resume checkpoint not found: $RESUME"
  exit 7
fi
for s in 1 2 4 6 8 9; do
  [ -d "$PAPER/data/train/Moon_$s/color" ] && [ -d "$PAPER/data/train/Moon_$s/label" ] \
    || { log "REFUSE: missing paper train scene Moon_$s"; exit 9; }
done

EXTRA=()
[ -n "$RESUME" ] && EXTRA=(--resume "$RESUME")

log "paper-split start run=$RUN seed=42 iters=$ITERS workers=$WORKERS resume=${RESUME:-none}"
"$PY" -u -m torch.distributed.run --nproc_per_node=2 \
  --master_addr 127.0.0.1 --master_port "$PORT" \
  tools/portable/lusnar_row_blv_ddp.py \
  --recipe M_ROW_BLV --run-name "$RUN" --seed 42 \
  --iters "$ITERS" --batch 48 --workers "$WORKERS" --amp bf16 --crop 512 --lr 6e-5 \
  --val-every 1000 --log-every 50 --no-val \
  --train-scenes "1,2,4,6,8,9" \
  --project-root "$PAPER" --data-root "$PAPER/data" \
  --list-dir "$PAPER/lists" --train-subdir train \
  --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
  "${EXTRA[@]}" \
  >>"$LOG" 2>&1 < /dev/null
rc=$?
log "paper-split end run=$RUN exit=$rc"
echo "$rc" > "$PAPER/logs/${RUN}.exitcode"
exit "$rc"
