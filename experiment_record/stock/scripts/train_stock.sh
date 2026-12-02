#!/usr/bin/env bash
# Stock MMSeg SegFormer-B2 reference training (paper split, 20k iters, b48/w6).
# Resource gates identical to the ablation matrix: another-training / cc1plus compile /
# GPU busy >800MiB / MemAvailable >= 20GiB / PSI <= 30. NO night-window restriction
# (user 2026-11-22: run all day; b48/w6 pin ~=13.8G is the safe configuration).
# Outputs live ONLY under official_split_compare/stock_repro/.
# Env: MAX_ITERS (default 20000), TRIAL=1 -> trial work_dir with 2000 iters.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
SR="$ROOT/official_split_compare/stock_repro"
PY=/home/cui/miniconda3/envs/lusnar_stock/bin/python
MAX_ITERS=${MAX_ITERS:-20000}
WORKERS=${WORKERS:-6}
BATCH=${BATCH:-24}
MIN_AVAIL_MB=${MIN_AVAIL_MB:-20000}
PSI_LIMIT=${PSI_LIMIT:-30}
RUN=${RUN:-segformer_b2_stock_20k}
TRIAL=${TRIAL:-0}
PORT=${PORT:-29691}
LOG="$SR/logs/${RUN}_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[stock $(date '+%F %T')] $*" | tee -a "$LOG"; }
mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
psi_avg10() { awk '/^some/ {gsub("avg10=", "", $2); print int($2)}' /proc/pressure/memory; }
compile_active() { pgrep -f 'cc1plus|conda-linux-gnu-c\+\+|ninja -v' >/dev/null 2>&1; }
train_active() { pgrep -f 'lusnar_row_blv_ddp.py|tools/train.py' >/dev/null 2>&1; }
gpu_busy() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 800 {f=1} END {exit !f}'; }

# trial mode overrides
CFG="$SR/configs/segformer_b2_lusnar_stock_20k.py"
if [ "$TRIAL" = "1" ]; then
  RUN="${RUN}_trial2k"; MAX_ITERS=2000
fi
if [ -d "$SR/work_dirs/$RUN" ] && [ -n "$(ls -A "$SR/work_dirs/$RUN" 2>/dev/null)" ]; then
  echo "REFUSE: $SR/work_dirs/$RUN exists"; exit 8
fi

# wait-loop gate
WAITED=0
while true; do
  AV=$(mem_avail_mb); PSI=$(psi_avg10); PSI=${PSI:-0}
  if [ "$AV" -lt "$MIN_AVAIL_MB" ]; then
    log "gate WAIT: available=${AV}MiB < ${MIN_AVAIL_MB}MiB"
  elif [ "$PSI" -gt "$PSI_LIMIT" ]; then
    log "gate WAIT: PSI avg10=${PSI}% > ${PSI_LIMIT}%"
  elif compile_active; then
    log "gate WAIT: foreign CUDA compile active"
  elif gpu_busy; then
    log "gate WAIT: GPU occupied by another compute job"
    sleep 600; continue
  elif train_active; then
    log "gate WAIT: another training instance active"
  else
    log "gate PASS: available=${AV}MiB PSI=${PSI}%"
    break
  fi
  WAITED=$((WAITED + 5)); [ "$WAITED" -ge 720 ] && { log "gate TIMEOUT 2h - stopping for human"; exit 9; }
  sleep 300
done

mkdir -p "$SR/logs"
export PYTHONPATH="$SR:$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true
cd "$ROOT" || exit 90

log "stock train start run=$RUN iters=$MAX_ITERS batch=$BATCH workers=$WORKERS trial=$TRIAL"
"$PY" -u -m torch.distributed.run --nproc_per_node=2 \
  --master_addr 127.0.0.1 --master_port "$PORT" \
  /mnt/data/LuSNAR_Seg/official_split_compare/stock_repro/scripts/train.py "$CFG" \
  --work-dir "$SR/work_dirs/$RUN" \
  --cfg-options \
    train_cfg.max_iters="$MAX_ITERS" \
    train_dataloader.batch_size="$BATCH" \
    train_dataloader.num_workers="$WORKERS" \
    param_scheduler.1.end="$MAX_ITERS" \
    default_hooks.checkpoint.interval=1000 \
  --amp \
  --launcher pytorch \
  >>"$LOG" 2>&1 < /dev/null
RC=$?
log "stock train end run=$RUN exit=$RC"
echo "$RC" > "$SR/logs/${RUN}.exitcode"
exit "$RC"
