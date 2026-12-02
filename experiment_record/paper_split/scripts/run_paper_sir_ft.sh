#!/usr/bin/env bash
# Paper-split SIR fine-tune line (follow-up to train_ROW_BLV_20k_paper_split).
#
# Base : official_split_compare/work_dirs/train_ROW_BLV_20k_paper_split/last.pth (iter 20000)
# 4 runs: SIL weight 0.1 / 0.2 x seeds 101 / 102, 2k iters, 1 GPU per lane
#         lane0 = GPU0 (sil 0.1, seeds 101 then 102)
#         lane1 = GPU1 (sil 0.2, seeds 101 then 102)
# Same SIR recipe as the competition fine-tune line (tools/run_sir_finetune.sh):
#   lr 3e-5, batch 32, crop 512, warmup 100, cosine to 10%, bf16, --no-val.
# Train scenes 1/2/4/6/8/9 only; Moon_3/5/7 labels are never read here.
#
# ISOLATION: all outputs under official_split_compare/. Never used for the
# competition submission.
set -uo pipefail

ROOT=/mnt/data/LuSNAR_Seg
PAPER="$ROOT/official_split_compare"
PY=$HOME/miniconda3/envs/lusnar/bin/python
BASE="$PAPER/work_dirs/train_ROW_BLV_20k_paper_split/last.pth"
ITERS=2000
BATCH=32
WORKERS=${WORKERS:-12}
LR=3e-5
LOG="$PAPER/logs/paper_sir_ft_$(date +%Y%m%d_%H%M%S).log"

export PYTHONPATH="$ROOT/tools/portable"
export PYTHONUNBUFFERED=1
unset PYTORCH_CUDA_ALLOC_CONF || true
cd "$ROOT" || exit 90
mkdir -p "$PAPER/logs" "$PAPER/lists" "$PAPER/results"

log() { echo "=== $* $(date '+%F %T') ===" | tee -a "$LOG"; }

if pgrep -f 'lusnar_row_blv_dd[p]' >/dev/null; then
  log "REFUSE: another lusnar_row_blv training run is active"
  exit 4
fi
[ -f "$BASE" ] || { log "REFUSE: base checkpoint missing $BASE"; exit 5; }
[ -f "$PAPER/data/smoke/cc_bank_index.json" ] || { log "REFUSE: paper smoke assets missing"; exit 6; }

run_ft() {
  local gpu=$1 tag=$2 sil=$3 seed=$4
  local run="paper_ft_${tag}"
  local wd="$PAPER/work_dirs/$run"
  local lg="$PAPER/logs/${run}_ubuntu.log"
  if [ -e "$wd" ] && [ -n "$(ls -A "$wd" 2>/dev/null)" ]; then
    log "REFUSE: work_dirs/$run exists and is not empty"; return 8
  fi
  log "lane$gpu start $run sil=$sil seed=$seed"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u tools/portable/lusnar_row_blv_ddp_sc.py \
    --recipe M_ROW_BLV --run-name "$run" \
    --iters "$ITERS" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 \
    --lr "$LR" --warmup 100 --cosine --min-lr-ratio 0.1 \
    --val-every 500 --log-every 50 --no-val \
    --train-scenes "1,2,4,6,8,9" \
    --init-from "$BASE" \
    --size-instance-loss --sil-weight "$sil" --seed "$seed" \
    --project-root "$PAPER" --data-root "$PAPER/data" \
    --list-dir "$PAPER/lists" --train-subdir train \
    --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
    >>"$lg" 2>&1 < /dev/null
  local rc=$?
  log "lane$gpu end $run exit $rc"
  return $rc
}

lane0() {
  run_ft 0 sir01_s101 0.1 101; local a=$?
  run_ft 0 sir01_s102 0.1 102; local b=$?
  log "lane0 done rc=$a/$b"
  return $(( a != 0 || b != 0 ))
}
lane1() {
  run_ft 1 sir02_s101 0.2 101; local a=$?
  run_ft 1 sir02_s102 0.2 102; local b=$?
  log "lane1 done rc=$a/$b"
  return $(( a != 0 || b != 0 ))
}

log "launch two paper SIR lanes"
lane0 & P0=$!
lane1 & P1=$!
wait $P0; R0=$?
wait $P1; R1=$?
log "both lanes finished rc=$R0/$R1"

for tag in sir01_s101 sir01_s102 sir02_s101 sir02_s102; do
  ckpt="$PAPER/work_dirs/paper_ft_${tag}/last.pth"
  if [ ! -f "$ckpt" ]; then log "MISSING $ckpt (skip eval)"; continue; fi
  log "paper eval $tag"
  "$PY" -u "$PAPER/scripts/eval_paper_split.py" \
    --checkpoint "$ckpt" \
    --out-dir "$PAPER/results/paper_ft_${tag}_eval" \
    --data-root "$PAPER/data" --project-root "$ROOT" --gpus 2 \
    >>"$LOG" 2>&1
  log "eval $tag exit $?"
done

log "summarize vs baseline"
"$PY" "$PAPER/scripts/summarize_paper_sir.py" >>"$LOG" 2>&1
log "summary exit $?"
log "all done"
