#!/usr/bin/env bash
# Resume the interrupted 2026-11-24 pipeline (supervisor died ~17:52-18:24 while the
# detached training child still finished iter_20000 at 18:24:44).
# Steps 1-2 (stock retrain + Moon_3/5/7 eval) already completed with rc=0, so this
# script only re-enters step3 and step4. Both supervisors are idempotent:
# a run with last.pth + result json is skipped, an un-evaluated 20000-iter run is
# evaluated directly without retraining.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
DEV="$ROOT/official_split_compare/dev_holdout"
LOG="$DEV/logs/resume_queue_$(date +%Y%m%d_%H%M%S).log"
log() { echo "[resume $(date '+%F %T')] $*" | tee -a "$LOG"; }

log "RESUME begin (step1/2 already done: stock train rc=0, stock eval pooled=89.73)"

log "step3 dev fold-1 (holdout Moon_6) V_B1C M_ROW seeds 43 44 begin"
cd "$DEV" || exit 91
ARMS="V_B1C M_ROW" SEEDS="43 44" BATCH=24 WORKERS=12 \
  bash scripts/matrix_supervisor_cui.sh >>"$LOG" 2>&1
RC3=$?
log "step3 end rc=$RC3"

if [ "$RC3" -eq 0 ]; then
  log "step4 dev fold-2 (holdout Moon_8) V_B1C M_ROW seeds 42 43 44 begin"
  HOLDOUT=8 ARMS="V_B1C M_ROW" SEEDS="42 43 44" BATCH=24 WORKERS=12 \
    bash scripts/matrix_supervisor_v6.sh >>"$LOG" 2>&1
  log "step4 end rc=$?"
else
  log "step4 SKIPPED (step3 failed rc=$RC3, site preserved)"
fi

log "RESUME finished"