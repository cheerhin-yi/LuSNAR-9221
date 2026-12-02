#!/usr/bin/env bash
# Dev-holdout ablation-matrix supervisor (stable-tier addendum §5, user-authorized 2026-11-21).
# Order: B (V_B1C) seed42 -> C (M_ROW) -> D (M_BLV) -> E (M_ROW_BLV) -> A0 stock-ref,
# then seeds 43/44 for the surviving matrix. Each 20k run follows the user's segmented
# rule: train ~1h to a 1000-iter checkpoint, stop cleanly, rest 10 min, resume.
# After EACH run completes: run the Moon_6 pooled eval automatically (eval_moon6.py).
# NEVER touches Moon_3/5/7, competition line, or paper_split outputs.
# Env: ARMS="V_B1C A0 M_ROW M_BLV M_ROW_BLV" SEEDS="42 43 44" WORKERS=12
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
DEV="$ROOT/official_split_compare/dev_holdout"
ARMS=${ARMS:-"V_B1C M_ROW M_BLV M_ROW_BLV A0"}
SEEDS=${SEEDS:-"42"}
WORKERS=${WORKERS:-8}
BATCH=${BATCH:-32}
LR=${LR:-6e-5}
MIN_AVAIL_MB=${MIN_AVAIL_MB:-24000}   # free available below 20GiB => WAIT (raised after 2026-11-21 cc1plus co-run incidents)
PY=$HOME/miniconda3/envs/lusnar/bin/python
SUP_LOG="$DEV/logs/matrix_supervisor_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[matrix $(date '+%F %T')] $*" | tee -a "$SUP_LOG"; }

mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
compile_active() { pgrep -f 'cc1plus|conda-linux-gnu-c\+\+|ninja -v' >/dev/null 2>&1; }
train_active() { pgrep -f 'lusnar_row_blv_ddp.py' >/dev/null 2>&1; }
ram_guard() {  # wait-loop gate: RAM headroom AND no foreign CUDA compile jobs
  local AV WAITED=0
  while true; do
    AV=$(mem_avail_mb)
    if [ "$AV" -lt "$MIN_AVAIL_MB" ]; then
      log "ram_guard WAIT: available=${AV}MiB < ${MIN_AVAIL_MB}MiB (round not started)"
    elif compile_active; then
      log "ram_guard WAIT: foreign CUDA compile active (cc1plus/c++), available=${AV}MiB"
    elif train_active; then
      log "ram_guard WAIT: another lusnar training already running, available=${AV}MiB"
    else
      log "ram_guard PASS: available=${AV}MiB, no compile jobs"
      return 0
    fi
    sleep 300; WAITED=$((WAITED + 5))
    [ "$WAITED" -ge 720 ] && { log "ram_guard TIMEOUT after 2h waiting — stopping for human"; return 9; }
  done
}

latest_ckpt() {  # newest iter_*.pth only (last.pth is rewritten every round)
  ls -v "$1"/iter_*.pth 2>/dev/null | tail -1
}

run_one() {  # run_one ARM SEED
  local ARM=$1 SEED=$2
  local RUN="train_${ARM}_20k_dev_moon6_s${SEED}"
  local WD="$DEV/work_dirs/$RUN"
  local L0; L0="$(latest_ckpt "$WD")"; local C0=0
  if [ -n "$L0" ]; then C0="${L0##*iter_}"; C0="${C0%.pth}"; fi
  if [ "$C0" -ge 20000 ] && [ -f "$DEV/results/moon6_eval_${ARM}_s${SEED}.json" ]; then
    log "SKIP $ARM seed$SEED (reached iter_$C0 + evaluated)"; return 0
  fi
  log "arm=$ARM seed=$SEED BEGIN"
  while true; do
    local LATEST; LATEST="$(latest_ckpt "$WD")"; LATEST="${LATEST:-}"
    local CUR=0 END
    if [ -n "$LATEST" ] && [[ "$LATEST" == *iter_*.pth ]]; then
      CUR="${LATEST##*iter_}"; CUR="${CUR%.pth}"
    fi
    [ "$CUR" -ge 20000 ] && { log "arm=$ARM seed=$SEED reached 20000"; break; }
    END=$((CUR + 2000)); [ "$END" -gt 20000 ] && END=20000
    ram_guard || return 9
    log "arm=$ARM seed=$SEED round: from_iter=$CUR end=$END"
    local RES=""
    [ "$CUR" -gt 0 ] && RES="$WD/iter_${CUR}.pth"
    local START_TS; START_TS=$(date +%s)
    if [ "$CUR" -gt 0 ]; then
      ARM="$ARM" SEED="$SEED" WORKERS="$WORKERS" ITERS="$END" \
        "$PY" -u -m torch.distributed.run --nproc_per_node=2 \
        --master_addr 127.0.0.1 --master_port 29671 \
        tools/portable/lusnar_row_blv_ddp.py \
        --recipe "$ARM" --run-name "$RUN" --seed "$SEED" \
        --iters "$END" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 --lr "$LR" \
        --val-every 1000 --log-every 50 --no-val \
        --train-scenes "1,2,4,8,9" \
        --project-root "$DEV" --data-root "$ROOT/official_split_compare/data" \
        --list-dir "$DEV/lists" --train-subdir train \
        --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
        --resume "$RES" >>"$DEV/logs/${RUN}_seg.log" 2>&1 </dev/null
    else
      ARM="$ARM" SEED="$SEED" WORKERS="$WORKERS" ITERS="$END" \
        "$PY" -u -m torch.distributed.run --nproc_per_node=2 \
        --master_addr 127.0.0.1 --master_port 29671 \
        tools/portable/lusnar_row_blv_ddp.py \
        --recipe "$ARM" --run-name "$RUN" --seed "$SEED" \
        --iters "$END" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 --lr "$LR" \
        --val-every 1000 --log-every 50 --no-val \
        --train-scenes "1,2,4,8,9" \
        --project-root "$DEV" --data-root "$ROOT/official_split_compare/data" \
        --list-dir "$DEV/lists" --train-subdir train \
        --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
        >>"$DEV/logs/${RUN}_seg.log" 2>&1 </dev/null
    fi
    local RC=$? DUR=$(( $(date +%s) - START_TS ))
    if [ "$RC" -ne 0 ]; then
      log "arm=$ARM seed=$SEED round FAILED rc=$RC after ${DUR}s from_iter=$CUR — site kept, STOPPED, waiting for human"
      return "$RC"
    fi
    log "arm=$ARM seed=$SEED round ok reached=$END duration=${DUR}s"
    if [ "$END" -ge 20000 ]; then break; fi
    log "arm=$ARM seed=$SEED resting 600s"; sleep 600
  done
  # auto-eval on Moon_6 holdout after training completes
  log "arm=$ARM seed=$SEED eval Moon_6 begin"
  "$PY" "$DEV/scripts/eval_moon6.py" \
    --checkpoint "$WD/last.pth" --label "${ARM}_s${SEED}" \
    >>"$DEV/logs/${RUN}_eval.log" 2>&1 </dev/null
  local ERC=$?
  log "arm=$ARM seed=$SEED eval exit=$ERC"
  return "$ERC"
}

export ROOT DEV WORKERS PY
cd "$ROOT" || exit 90
export PYTHONPATH="$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true

log "matrix start arms=[$ARMS] seeds=[$SEEDS] workers=$WORKERS batch=$BATCH lr=$LR"
FAILED=0
for SEED in $SEEDS; do
  for ARM in $ARMS; do
    if ! run_one "$ARM" "$SEED"; then
      log "matrix STOPPED at arm=$ARM seed=$SEED (failure preserved)"; FAILED=1; break 2
    fi
    log "resting 600s between heavy runs"; sleep 600
  done
done
[ "$FAILED" -eq 0 ] && log "matrix ALL DONE" || log "matrix ended with failure"
exit "$FAILED"