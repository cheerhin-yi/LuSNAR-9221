#!/usr/bin/env bash
# Segmented supervisor for the paper-split 20k training (user rule 2026-11-16):
# each round trains ~1h to a 1000-iter checkpoint boundary, stops cleanly (normal
# exit, checkpoint already on disk), rests 10 min, then resumes from the newest
# checkpoint. Repeats until iter 20000. On a FAILED round it stops immediately,
# keeps the site untouched and waits for a human - never auto-retries.
#
# Env: WORKERS (default 12), STEP (round size, default 2000 iters), TARGET (20000)
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
RUN=train_ROW_BLV_20k_paper_split
WORKERS=${WORKERS:-12}
STEP=${STEP:-2000}
TARGET=${TARGET:-20000}
SUP_LOG="$PAPER/logs/supervisor_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[supervisor $(date '+%F %T')] $*" | tee -a "$SUP_LOG"; }

latest_ckpt() {
  ls -v "$PAPER/work_dirs/$RUN"/iter_*.pth 2>/dev/null | tail -1 || true
}

log "supervisor start workers=$WORKERS step=$STEP target=$TARGET"
while true; do
  LATEST="$(latest_ckpt)"
  CUR=0
  if [ -n "$LATEST" ]; then
    CUR="${LATEST##*iter_}"; CUR="${CUR%.pth}"
  fi
  if [ "$CUR" -ge "$TARGET" ]; then
    log "DONE: newest checkpoint iter=$CUR >= target=$TARGET"
    exit 0
  fi
  END=$((CUR + STEP)); [ "$END" -gt "$TARGET" ] && END=$TARGET
  log "round begin: from_iter=$CUR round_end=$END workers=$WORKERS"

  START_TS=$(date +%s)
  if [ "$CUR" -gt 0 ]; then
    WORKERS="$WORKERS" ITERS="$END" RESUME="$LATEST" \
      bash "$PAPER/scripts/train_paper_split.sh"
  else
    WORKERS="$WORKERS" ITERS="$END" \
      bash "$PAPER/scripts/train_paper_split.sh"
  fi
  RC=$?
  DUR=$(( $(date +%s) - START_TS ))
  if [ "$RC" -ne 0 ]; then
    log "round FAILED rc=$RC after ${DUR}s at from_iter=$CUR - site kept, supervisor stopped, waiting for human"
    exit "$RC"
  fi
  log "round ok: reached=$END duration=${DUR}s"

  if [ "$END" -ge "$TARGET" ]; then
    log "ALL DONE target=$TARGET reached"
    exit 0
  fi
  log "resting 600s (heavy-load spacing) before next round"
  sleep 600
done
