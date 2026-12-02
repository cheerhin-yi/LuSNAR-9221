#!/usr/bin/env bash
# Pre-registered attribution-ladder training on the official paper split.
# Frozen list: official_split_compare/results/preregistration_2026-11-24.md §6.
#
# Usage: ARM=A0 SEED=42 BATCH=48 WORKERS=6 bash train_ladder.sh
# Outputs live ONLY under official_split_compare/ (never the competition line).
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
ARM=${ARM:?set ARM (A0|V_B1C|M_ROW|M_BLV|M_ROW_BLV)}
SEED=${SEED:-42}
BATCH=${BATCH:-48}
WORKERS=${WORKERS:-6}
ITERS=${ITERS:-20000}
RESUME=${RESUME:-}
PORT=${PORT:-29661}
PY=$HOME/miniconda3/envs/lusnar/bin/python
RUN="train_${ARM}_20k_paper_s${SEED}_b${BATCH}"
LOG="$PAPER/logs/${RUN}_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[ladder $(date '+%F %T')] $*" | tee -a "$LOG"; }
mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
psi_avg10() { awk '/^some/ {gsub("avg10=", "", $2); print int($2)}' /proc/pressure/memory; }
compile_active() { pgrep -f 'cc1plus|conda-linux-gnu-c\+\+|ninja -v' >/dev/null 2>&1; }
train_active() { pgrep -f 'lusnar_row_blv_ddp.py|tools/train.py' >/dev/null 2>&1; }
gpu_busy() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 800 {f=1} END {exit !f}'; }

if [ -z "$RESUME" ] && [ -e "$PAPER/work_dirs/$RUN" ] && [ -n "$(ls -A "$PAPER/work_dirs/$RUN" 2>/dev/null)" ]; then
  log "REFUSE: $PAPER/work_dirs/$RUN exists and is not empty (set RESUME=... to continue)"; exit 8
fi
if [ -n "$RESUME" ] && [ ! -f "$RESUME" ]; then log "REFUSE: resume ckpt missing: $RESUME"; exit 7; fi

WAITED=0
while true; do
  AV=$(mem_avail_mb); PSI=$(psi_avg10); PSI=${PSI:-0}
  if [ "$AV" -lt 24000 ]; then log "gate WAIT: available=${AV}MiB"
  elif [ "$PSI" -gt 30 ]; then log "gate WAIT: PSI avg10=${PSI}%"
  elif compile_active; then log "gate WAIT: foreign CUDA compile"
  elif gpu_busy; then log "gate WAIT: GPU occupied"; sleep 600; continue
  elif train_active; then log "gate WAIT: another training active"
  else log "gate PASS: available=${AV}MiB PSI=${PSI}%"; break
  fi
  WAITED=$((WAITED + 5)); [ "$WAITED" -ge 720 ] && { log "gate TIMEOUT 2h"; exit 9; }
  sleep 300
done

export PYTHONPATH="$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true
cd "$ROOT" || exit 90
mkdir -p "$PAPER/logs" "$PAPER/lists" "$PAPER/results"

EXTRA=()
[ -n "$RESUME" ] && EXTRA=(--resume "$RESUME")

log "ladder start run=$RUN arm=$ARM seed=$SEED iters=$ITERS batch=$BATCH workers=$WORKERS resume=${RESUME:-none}"
"$PY" -u -m torch.distributed.run --nproc_per_node=2 \
  --master_addr 127.0.0.1 --master_port "$PORT" \
  tools/portable/lusnar_row_blv_ddp.py \
  --recipe "$ARM" --run-name "$RUN" --seed "$SEED" \
  --iters "$ITERS" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 --lr 6e-5 \
  --val-every 1000 --log-every 50 --no-val \
  --train-scenes "1,2,4,6,8,9" \
  --project-root "$PAPER" --data-root "$PAPER/data" \
  --list-dir "$PAPER/lists" --train-subdir train \
  --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
  "${EXTRA[@]}" >>"$LOG" 2>&1 < /dev/null
rc=$?
log "ladder end run=$RUN exit=$rc"
echo "$rc" > "$PAPER/logs/${RUN}.exitcode"
exit "$rc"
