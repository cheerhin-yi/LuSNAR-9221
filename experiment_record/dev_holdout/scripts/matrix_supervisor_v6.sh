#!/usr/bin/env bash
# Dev-holdout ablation supervisor v6 (cui session, generic fold).
#
# Same resource gates and 2k-round chaining as v5 (`matrix_supervisor_cui.sh`), but
# the holdout scene is a parameter so the pre-registered second fold can run without
# editing frozen code.
#   HOLDOUT=6 (fold 1, default) -> train Moon_1/2/4/8/9, lists/        , eval moon6
#   HOLDOUT=8 (fold 2)          -> train Moon_1/2/4/6/9, lists_fold2/  , eval moon8
# Batch 24 / workers 12 is the proven-safe configuration; NEVER touches Moon_3/5/7
# or the competition line.
# Env: ARMS SEEDS BATCH WORKERS LR MIN_AVAIL_MB PSI_LIMIT HOLDOUT LIST_DIR_NAME
set -uo pipefail

# HOLD added 2026-11-25 17:19 Asia/Shanghai by the read-only audit takeover.
# Fold-2 (hold out Moon_8) must not start automatically. The original script is
# matrix_supervisor_v6.sh.bak_20261125_audit_hold. The live Moon_6 queue does not
# source this file until step3 returns, so M_ROW seed44 can still finish.
echo "[matrix-v6 HOLD $(date '+%F %T')] REFUSE fold-2: audit_20261125 says the dev line must not auto-expand. Backup=matrix_supervisor_v6.sh.bak_20261125_audit_hold" >&2
exit 76


ROOT=/mnt/data/LuSNAR_Seg
DEV="$ROOT/official_split_compare/dev_holdout"
HOLDOUT=${HOLDOUT:-6}
TAG="moon${HOLDOUT}"
if [ "$HOLDOUT" = "6" ]; then
  LIST_DIR_NAME=${LIST_DIR_NAME:-lists}
elif [ "$HOLDOUT" = "8" ]; then
  LIST_DIR_NAME=${LIST_DIR_NAME:-lists_fold2}
else
  echo "REFUSE: unsupported HOLDOUT=$HOLDOUT (only 6 or 8 pre-registered)"; exit 6
fi
TRAIN_SCENES=""
for S in 1 2 4 6 8 9; do
  [ "$S" = "$HOLDOUT" ] && continue
  TRAIN_SCENES="${TRAIN_SCENES:+$TRAIN_SCENES,}$S"
done
ARMS=${ARMS:-"V_B1C M_ROW"}
SEEDS=${SEEDS:-"43 44"}
WORKERS=${WORKERS:-12}
BATCH=${BATCH:-24}
LR=${LR:-6e-5}
MIN_AVAIL_MB=${MIN_AVAIL_MB:-24000}
PSI_LIMIT=${PSI_LIMIT:-30}
PY=$HOME/miniconda3/envs/lusnar/bin/python
SUP_LOG="$DEV/logs/matrix_supervisor_v6_${TAG}_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[matrix-v6 $TAG $(date '+%F %T')] $*" | tee -a "$SUP_LOG"; }

mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
psi_avg10() { awk '/^some/ {gsub("avg10=", "", $2); print int($2)}' /proc/pressure/memory; }
compile_active() { pgrep -f 'cc1plus|conda-linux-gnu-c\+\+|ninja -v' >/dev/null 2>&1; }
train_active() { pgrep -f 'lusnar_row_blv_ddp.py|tools/train.py' >/dev/null 2>&1; }
gpu_busy() {
  nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk '$1 > 800 {found=1} END {exit !found}'
}
ram_guard() {
  local AV PSI WAITED=0
  while true; do
    AV=$(mem_avail_mb); PSI=$(psi_avg10); PSI=${PSI:-0}
    if [ "$AV" -lt "$MIN_AVAIL_MB" ]; then
      log "ram_guard WAIT: available=${AV}MiB < ${MIN_AVAIL_MB}MiB"
    elif [ "$PSI" -gt "$PSI_LIMIT" ]; then
      log "ram_guard WAIT: memory PSI avg10=${PSI}% > ${PSI_LIMIT}% (host busy)"
    elif compile_active; then
      log "ram_guard WAIT: foreign CUDA compile active (cc1plus), available=${AV}MiB"
    elif gpu_busy; then
      log "ram_guard WAIT: GPU occupied by another compute job - waiting, no timeout"
      sleep 600; continue
    elif train_active; then
      log "ram_guard WAIT: another lusnar training already running, available=${AV}MiB"
    else
      log "ram_guard PASS: available=${AV}MiB, PSI=${PSI}%, no compile/train/GPU conflicts"
      return 0
    fi
    WAITED=$((WAITED + 5))
    [ "$WAITED" -ge 720 ] && { log "ram_guard TIMEOUT: 2h waiting - stopping for human"; return 9; }
    sleep 300
  done
}

latest_ckpt() { ls -v "$1"/iter_*.pth 2>/dev/null | tail -1; }

train_cmd() {  # train_cmd ARM SEED RUN END RESUME(or empty)
  local ARM=$1 SEED=$2 RUN=$3 END=$4 RES=$5
  local EXTRA=()
  [ -n "$RES" ] && EXTRA=(--resume "$RES")
  "$PY" -u -m torch.distributed.run --nproc_per_node=2 \
    --master_addr 127.0.0.1 --master_port 29672 \
    tools/portable/lusnar_row_blv_ddp.py \
    --recipe "$ARM" --run-name "$RUN" --seed "$SEED" \
    --iters "$END" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 --lr "$LR" \
    --val-every 1000 --log-every 50 --no-val \
    --train-scenes "$TRAIN_SCENES" \
    --project-root "$DEV" --data-root "$ROOT/official_split_compare/data" \
    --list-dir "$DEV/$LIST_DIR_NAME" --train-subdir train \
    --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
    "${EXTRA[@]}" >>"$DEV/logs/${RUN}_seg.log" 2>&1 </dev/null
}

run_one() {  # run_one ARM SEED
  local ARM=$1 SEED=$2
  local RUN="train_${ARM}_20k_dev_${TAG}_s${SEED}_b${BATCH}"
  local WD="$DEV/work_dirs/$RUN"
  if [ -f "$WD/last.pth" ] && [ -f "$DEV/results/${TAG}_eval_${ARM}_s${SEED}_b${BATCH}.json" ]; then
    log "SKIP $ARM seed$SEED (complete + evaluated)"; return 0
  fi
  log "arm=$ARM seed=$SEED holdout=$TAG train_scenes=$TRAIN_SCENES BEGIN (batch=$BATCH workers=$WORKERS)"
  while true; do
    local LATEST; LATEST="$(latest_ckpt "$WD")"; LATEST="${LATEST:-}"
    local CUR=0 END
    if [ -n "$LATEST" ]; then
      CUR="${LATEST##*iter_}"; CUR="${CUR%.pth}"
    fi
    [ "$CUR" -ge 20000 ] && { log "arm=$ARM seed=$SEED reached 20000"; break; }
    END=$((CUR + 2000)); [ "$END" -gt 20000 ] && END=20000
    ram_guard || return 9
    log "arm=$ARM seed=$SEED round: from_iter=$CUR end=$END"
    local RES=""
    [ "$CUR" -gt 0 ] && RES="$WD/iter_${CUR}.pth"
    local START_TS; START_TS=$(date +%s)
    train_cmd "$ARM" "$SEED" "$RUN" "$END" "$RES"
    local RC=$? DUR=$(( $(date +%s) - START_TS ))
    if [ "$RC" -ne 0 ]; then
      log "arm=$ARM seed=$SEED round FAILED rc=$RC after ${DUR}s from_iter=$CUR — site kept, STOPPED for human"
      return "$RC"
    fi
    log "arm=$ARM seed=$SEED round ok reached=$END duration=${DUR}s"
    if [ "$END" -ge 20000 ]; then break; fi
  done
  log "arm=$ARM seed=$SEED eval $TAG begin"
  "$PY" "$DEV/scripts/eval_holdout.py" \
    --checkpoint "$WD/last.pth" --scene "Moon_${HOLDOUT}" \
    --label "${ARM}_s${SEED}_b${BATCH}" \
    >>"$DEV/logs/${RUN}_eval.log" 2>&1 </dev/null
  local ERC=$?
  log "arm=$ARM seed=$SEED eval exit=$ERC"
  return "$ERC"
}

cd "$ROOT" || exit 90
export PYTHONPATH="$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true

log "matrix-v6 start arms=[$ARMS] seeds=[$SEEDS] batch=$BATCH workers=$WORKERS holdout=$TAG list_dir=$LIST_DIR_NAME"
FAILED=0
for SEED in $SEEDS; do
  for ARM in $ARMS; do
    if ! run_one "$ARM" "$SEED"; then
      log "matrix-v6 STOPPED at arm=$ARM seed=$SEED (failure preserved)"; FAILED=1; break 2
    fi
  done
done
[ "$FAILED" -eq 0 ] && log "matrix-v6 ALL DONE" || log "matrix-v6 ended with failure"
exit "$FAILED"
