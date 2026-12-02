#!/usr/bin/env bash
# Attribution-ladder supervisor (pre-registered order, official paper split).
# After each 20k run it evaluates ONCE with the frozen single-scale protocol and
# continues. A failed round stops the queue (no auto-retry, site preserved).
#
# Frozen run list (preregistration_2026-11-24.md §6):
#   A0 s42 -> B s42,43,44 -> C s42,43,44   (E s42 already exists as first run)
# E seeds 43/44 are NOT queued: they depend on the BLV decision.
#
# Env: CONFIGS="A0:42 V_B1C:42 V_B1C:43 ..." BATCH WORKERS
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
CONFIGS=${CONFIGS:-"A0:42 V_B1C:42 V_B1C:43 V_B1C:44 M_ROW:42 M_ROW:43 M_ROW:44"}
BATCH=${BATCH:-48}
WORKERS=${WORKERS:-6}
PY=$HOME/miniconda3/envs/lusnar/bin/python
PYEVAL=$PY
SUP_LOG="$PAPER/logs/ladder_supervisor_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[ladder-sup $(date '+%F %T')] $*" | tee -a "$SUP_LOG"; }

log "ladder-sup start configs=[$CONFIGS] batch=$BATCH workers=$WORKERS"
FAILED=0
for CFG in $CONFIGS; do
  ARM=${CFG%%:*}; SEED=${CFG##*:}
  RUN="train_${ARM}_20k_paper_s${SEED}_b${BATCH}"
  WD="$PAPER/work_dirs/$RUN"
  if [ -f "$WD/last.pth" ]; then
    log "SKIP train $ARM seed$SEED (last.pth exists)"
  else
    log "train begin $ARM seed$SEED"
    ARM="$ARM" SEED="$SEED" BATCH="$BATCH" WORKERS="$WORKERS" \
      bash "$PAPER/scripts/train_ladder.sh"
    RC=$?
    if [ "$RC" -ne 0 ]; then
      log "train FAILED $ARM seed$SEED rc=$RC — stopping queue"; FAILED=1; break
    fi
    log "train done $ARM seed$SEED"
  fi
  LOG_TAG="ladder_${ARM}_s${SEED}_b${BATCH}"
  if ls "$PAPER/results/ladder"/official_${LOG_TAG}_*.json >/dev/null 2>&1; then
    log "SKIP eval $ARM seed$SEED (result exists)"
  else
    log "eval begin $ARM seed$SEED"
    "$PYEVAL" "$PAPER/scripts/eval_official_single.py" \
      --checkpoint "$WD/last.pth" --label "$LOG_TAG" --gpus 2 \
      >>"$SUP_LOG" 2>&1
    ERC=$?
    log "eval end $ARM seed$SEED rc=$ERC"
    [ "$ERC" -ne 0 ] && { log "eval failed — continuing to next config is BLOCKED"; FAILED=1; break; }
  fi
done
[ "$FAILED" -eq 0 ] && log "ladder-sup ALL DONE" || log "ladder-sup stopped with failure"
exit "$FAILED"
