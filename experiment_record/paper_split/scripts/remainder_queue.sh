#!/usr/bin/env bash
# Remainder queue (pre-registration amendment #1).
# Waits for the running stock->seeds->fold2 pipeline to finish, then:
#   1) ROW mechanism analysis on fold-1/2 B,C seed42 checkpoints
#   2) fold-1 D seeds 43/44 (descriptive) and E seeds 43/44 (BLV decision)
#   3) aggregate seeds and read the pre-registered BLV verdict
#   4) official attribution ladder: A0 s42, B s42/43/44, C s42/43/44 (b48/w6)
#   5) only if BLV is kept: official E 43/44 + fold-2 E 42/43/44
#
# NEVER touches the competition line. One GPU queue, no parallelism.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
DEV="$PAPER/dev_holdout"
PY=$HOME/miniconda3/envs/lusnar/bin/python
PIPE_PID=${PIPE_PID:-28044}
PIPE_LOG=$(ls -t "$PAPER/stock_repro/logs"/pipeline_*.log 2>/dev/null | head -1)
QUEUE_LOG="$PAPER/logs/remainder_queue_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[remainder $(date '+%F %T')] $*" | tee -a "$QUEUE_LOG"; }
active_train() { pgrep -f 'lusnar_row_blv_ddp.py|tools/train.py' >/dev/null 2>&1; }

log "waiting for pipeline pid=$PIPE_PID (log=$PIPE_LOG)"
while kill -0 "$PIPE_PID" 2>/dev/null; do sleep 300; done
log "pipeline pid exited"

if [ -z "$PIPE_LOG" ] || ! grep -q "step4 fold-2 queue end rc=0" "$PIPE_LOG"; then
  log "ABORT: pipeline did not finish step4 cleanly; refusing to continue automatically"
  exit 10
fi
log "pipeline step1-4 clean"

# ---------- 1) mechanism analysis (inference only, uses both GPUs) ----------
mkdir -p "$DEV/results/mechanism"
run_mech() {  # run_mech <scene> <ckpt> <label>
  log "mechanism begin scene=$1 label=$3"
  "$PY" "$DEV/scripts/analyze_rowbands.py" \
    --checkpoint "$2" --scene "$1" --label "$3" \
    --out-dir "$DEV/results/mechanism" --shift-limit 200 --gpus 2 \
    >>"$QUEUE_LOG" 2>&1
  log "mechanism end scene=$1 label=$3 rc=$?"
}
F1="$DEV/work_dirs"
for ARM in V_B1C M_ROW; do
  CK="$F1/train_${ARM}_20k_dev_moon6_s42_b24/last.pth"
  [ -f "$CK" ] && run_mech Moon_6 "$CK" "${ARM}_s42_b24_moon6" || log "skip mech $ARM (missing $CK)"
done
for ARM in V_B1C M_ROW; do
  CK="$F1/train_${ARM}_20k_dev_moon8_s42_b24/last.pth"
  [ -f "$CK" ] && run_mech Moon_8 "$CK" "${ARM}_s42_b24_moon8" || log "skip mech $ARM (missing $CK)"
done
log "mechanism merge begin"
"$PY" "$DEV/scripts/merge_mechanism.py" \
  --out "$PAPER/results/mechanism_summary_2026-11-24" >>"$QUEUE_LOG" 2>&1
log "mechanism merge rc=$?"

# ---------- 2) fold-1 D and E seeds 43/44 ----------
log "fold-1 D seeds 43/44 begin"
cd "$DEV" || exit 91
ARMS="M_BLV" SEEDS="43 44" BATCH=24 WORKERS=12 \
  bash scripts/matrix_supervisor_cui.sh >>"$QUEUE_LOG" 2>&1
log "fold-1 D rc=$?"
log "fold-1 E seeds 43/44 begin"
ARMS="M_ROW_BLV" SEEDS="43 44" BATCH=24 WORKERS=12 \
  bash scripts/matrix_supervisor_cui.sh >>"$QUEUE_LOG" 2>&1
log "fold-1 E rc=$?"

# ---------- 3) aggregate + BLV verdict ----------
log "seed aggregation begin"
"$PY" "$DEV/scripts/summarize_seeds.py" --out "$PAPER/results/seed_summary_2026-11-24" \
  >>"$QUEUE_LOG" 2>&1
BLV_KEPT=$("$PY" - <<'PY'
import json
from pathlib import Path
p=Path('/mnt/data/LuSNAR_Seg/official_split_compare/results/seed_summary_2026-11-24.json')
try:
    print('yes' if json.loads(p.read_text())['decisions']['BLV_kept'] else 'no')
except Exception:
    print('no')
PY
)
log "pre-registered BLV verdict: kept=$BLV_KEPT (see results/seed_summary_2026-11-24.md)"

# ---------- 4) official ladder ----------
log "official ladder begin (A0, B x3, C x3)"
CONFIGS="A0:42 V_B1C:42 V_B1C:43 V_B1C:44 M_ROW:42 M_ROW:43 M_ROW:44" \
BATCH=48 WORKERS=6 \
  bash "$PAPER/scripts/ladder_supervisor.sh" >>"$QUEUE_LOG" 2>&1
log "official ladder rc=$?"
log "ladder summary begin"
"$PY" "$PAPER/scripts/summarize_ladder.py" \
  --out "$PAPER/results/ladder_summary_2026-11-24" >>"$QUEUE_LOG" 2>&1
log "ladder summary rc=$?"

# ---------- 5) conditional BLV additions ----------
if [ "$BLV_KEPT" = "yes" ]; then
  log "BLV kept -> official E seeds 43/44"
  CONFIGS="M_ROW_BLV:43 M_ROW_BLV:44" BATCH=48 WORKERS=6 \
    bash "$PAPER/scripts/ladder_supervisor.sh" >>"$QUEUE_LOG" 2>&1
  log "official E rc=$?"
  log "BLV kept -> fold-2 E seeds 42/43/44"
  cd "$DEV" || exit 92
  HOLDOUT=8 ARMS="M_ROW_BLV" SEEDS="42 43 44" BATCH=24 WORKERS=12 \
    bash scripts/matrix_supervisor_v6.sh >>"$QUEUE_LOG" 2>&1
  log "fold-2 E rc=$?"
else
  log "BLV dropped by rule -> no extra E runs"
fi

log "final ladder summary refresh"
"$PY" "$PAPER/scripts/summarize_ladder.py" \
  --out "$PAPER/results/ladder_summary_2026-11-24" >>"$QUEUE_LOG" 2>&1
log "final ladder summary rc=$?"

log "REMAINDER QUEUE DONE"
