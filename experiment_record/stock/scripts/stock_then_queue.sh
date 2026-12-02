#!/usr/bin/env bash
# One-shot pipeline (2026-11-24):
#   1) stock SegFormer-B2 retrain on the corrected label-id list (b24/w6)
#   2) stock evaluation on Moon_3/5/7 (single-scale sliding window)
#   3) dev-fold-1 seed queue (B/C, seeds 43/44) via matrix_supervisor_cui.sh
# The supervisor's resource gate waits for the GPU to be free, so step 3 starts only
# after steps 1-2 finish. Everything is harness-managed as ONE background job.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
SR="$ROOT/official_split_compare/stock_repro"
DEV="$ROOT/official_split_compare/dev_holdout"
LOG="$SR/logs/pipeline_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[pipeline $(date '+%F %T')] $*" | tee -a "$LOG"; }

log "step1 stock retrain begin"
cd "$SR" || exit 90
BATCH=24 WORKERS=6 RUN=segformer_b2_stock_20k MAX_ITERS=20000 \
  bash scripts/train_stock.sh >>"$LOG" 2>&1
RC1=$?
log "step1 stock retrain end rc=$RC1"

if [ "$RC1" -eq 0 ]; then
  log "step2 stock eval begin"
  /home/cui/miniconda3/envs/lusnar_stock/bin/python scripts/eval_stock_split.py \
    --gpus 2 >>"$LOG" 2>&1
  log "step2 stock eval end rc=$?"
else
  log "step2 SKIPPED (training failed)"
fi

log "step3 dev fold-1 seed queue (V_B1C M_ROW, seeds 43 44) begin"
cd "$DEV" || exit 91
ARMS="V_B1C M_ROW" SEEDS="43 44" BATCH=24 WORKERS=12 \
  bash scripts/matrix_supervisor_cui.sh >>"$LOG" 2>&1
log "step3 dev queue end rc=$?"

log "step4 dev fold-2 (holdout Moon_8) B/C seeds 42 43 44 begin"
cd "$DEV" || exit 92
HOLDOUT=8 ARMS="V_B1C M_ROW" SEEDS="42 43 44" BATCH=24 WORKERS=12 \
  bash scripts/matrix_supervisor_v6.sh >>"$LOG" 2>&1
log "step4 fold-2 queue end rc=$?"
