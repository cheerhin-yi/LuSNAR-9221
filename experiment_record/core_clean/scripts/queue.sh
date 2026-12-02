#!/bin/bash
# Clean official-split ablation. Four arms differ only by ROW and BLV.
# Train Moon_1/2/4/6/8/9, no validation, then one official-test eval of last.pth.
# Does not select checkpoints on Moon_3/5/7 and does not start the dev fold-2.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/data/LuSNAR_Seg
CORE=$ROOT/official_split_compare/core_clean
PAPER=$ROOT/official_split_compare
PY=/home/cui/miniconda3/envs/lusnar/bin/python
PORT=29681
BATCH=24
WORKERS=6
ITERS=20000
LOG=$CORE/logs/queue.log

mkdir -p "$CORE/logs" "$CORE/results" "$CORE/lists" "$CORE/work_dirs"
exec >>"$LOG" 2>&1
echo "QUEUE start $(date '+%F %T') batch=$BATCH workers=$WORKERS"

xid_now() {
  journalctl -k -b --no-pager -g 'Xid|fallen off' 2>/dev/null | grep -Ev 'No entries|^--' || true
}
XID0=$(xid_now)
printf '%s\n' "$XID0" > "$CORE/logs/xid_baseline.txt"

fail() { echo "FAILED: $*"; exit 1; }

gpus_ready() {
  local m ok=1
  while read -r m; do
    m=${m// /}
    [ -n "$m" ] || continue
    [ "$m" -ge 26000 ] || ok=0
  done < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  [ "$ok" = "1" ]
}

wait_resources() {
  local n=0 av psi xid
  while true; do
    xid=$(xid_now)
    [ "$xid" = "$XID0" ] || fail "new Xid or GPU fell off"
    [ "$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')" = "2" ] || fail "GPU count is not 2"
    av=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    psi=$(awk '/^some/ {gsub("avg10=","",$2); print int($2+0)}' /proc/pressure/memory)
    psi=${psi:-0}
    if ! gpus_ready || [ "$av" -lt 24000 ] || [ "$psi" -gt 30 ]; then
      n=$((n + 1))
      echo "WAIT resources n=$n avail=${av}MiB psi=$psi $(date '+%F %T')"
      [ "$n" -ge 24 ] && fail "resources stayed busy for about 2 hours"
      sleep 300
      continue
    fi
    return 0
  done
}

clean_caches() {
  echo "cache clean begin $(date '+%F %T') cached_kb=$(awk '/^Cached:/ {print $2}' /proc/meminfo)"
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' || fail "drop_caches failed"
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' || fail "drop_caches failed"
  echo "cache clean done $(date '+%F %T') avail_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo) cached_kb=$(awk '/^Cached:/ {print $2}' /proc/meminfo)"
  nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader
}

ckpt_meta() {
  sudo -n -u cui "$PY" -c "import torch; ck=torch.load('$1', map_location='cpu', weights_only=False); print(int(ck.get('iter') or 0)); print(ck.get('recipe') or '')"
}

train_one() {
  local recipe=$1 seed=$2
  local run="train_${recipe}_20k_core_s${seed}_b${BATCH}"
  local wd="$CORE/work_dirs/$run"
  sudo -n -u cui mkdir -p "$wd"
  local last="$wd/last.pth"
  if [ -f "$last" ]; then
    local it rec
    it=$(ckpt_meta "$last" | sed -n '1p')
    rec=$(ckpt_meta "$last" | sed -n '2p')
    if [ "$it" -ge "$ITERS" ] && [ "$rec" = "$recipe" ]; then
      echo "SKIP train $run iter=$it"
      return 0
    fi
  fi
  local resume="" rec
  if [ -f "$last" ]; then
    resume="$last"
  else
    resume=$(sudo -n -u cui "$PY" -c "
from pathlib import Path
wd=Path('$wd')
best=None; best_it=-1
for p in wd.glob('iter_*.pth'):
    it=int(p.stem.split('_')[1])
    if it>best_it:
        best_it=it; best=p
print('' if best is None else best)
")
  fi
  if [ -n "$resume" ]; then
    rec=$(ckpt_meta "$resume" | sed -n '2p')
    [ "$rec" = "$recipe" ] || fail "$run resume recipe $rec != $recipe"
  fi
  wait_resources
  clean_caches
  wait_resources
  echo "START $recipe seed=$seed resume=${resume:-none} $(date '+%F %T')"
  local rc=0
  local -a extra=()
  [ -n "$resume" ] && extra=(--resume "$resume")
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
    "$PY" -u -m torch.distributed.run --nproc_per_node=2 \
      --master_addr 127.0.0.1 --master_port "$PORT" \
      "$ROOT/tools/portable/lusnar_row_blv_ddp.py" \
      --recipe "$recipe" --run-name "$run" --seed "$seed" \
      --iters "$ITERS" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 --lr 6e-5 \
      --val-every 1000 --log-every 50 --no-val \
      --train-scenes "1,2,4,6,8,9" \
      --project-root "$CORE" --data-root "$PAPER/data" \
      --list-dir "$CORE/lists" --train-subdir train \
      --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
      "${extra[@]}" \
      >> "$CORE/logs/${run}.log" 2>&1 < /dev/null || rc=$?
  echo "$rc" > "$CORE/logs/${run}.exitcode"
  [ "$rc" = "0" ] || fail "$run train exit $rc"
  local it
  it=$(ckpt_meta "$last" | sed -n '1p')
  [ "$it" = "$ITERS" ] || fail "$run last.pth iter=$it"
  if grep -Eq 'Moon_(3|5|7)/' "$CORE/lists/train_scenes.txt"; then
    fail "$run train list contains an official test scene"
  fi
  local n
  n=$(wc -l < "$CORE/lists/train_scenes.txt")
  [ "$n" = "8551" ] || fail "$run train list has $n lines, expected 8551"
  echo "TRAIN_OK $run list_lines=$n $(date '+%F %T')"
}

eval_one() {
  local recipe=$1 seed=$2
  local run="train_${recipe}_20k_core_s${seed}_b${BATCH}"
  local label="${recipe}_s${seed}"
  if compgen -G "$CORE/results/official_${label}_*.json" > /dev/null; then
    echo "SKIP eval $label"
    return 0
  fi
  wait_resources
  echo "EVAL $label $(date '+%F %T')"
  local rc=0
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$ROOT/tools/portable:$PAPER/scripts" PYTHONUNBUFFERED=1 \
    "$PY" -u "$PAPER/scripts/eval_official_single.py" \
      --checkpoint "$CORE/work_dirs/$run/last.pth" \
      --label "$label" \
      --out-dir "$CORE/results" \
      --data-root "$PAPER/data" \
      --project-root "$ROOT" \
      --gpus 2 \
      --keep-hist \
      >> "$CORE/logs/eval_${label}.log" 2>&1 < /dev/null || rc=$?
  [ "$rc" = "0" ] || fail "$label eval exit $rc"
  local j
  j=$(ls -t "$CORE/results/official_${label}_"*.json | head -1)
  sudo -n -u cui "$PY" -c "import json; d=json.load(open('$j')); print('SCORE %s pooled=%.6f scene_mean=%.6f n=%s json=%s' % (d.get('config_label'), d['pooled_overall_mIoU'], d['paper_score_scene_mean_mIoU'], d['n_images'], '$j'))"
}

for seed in 42 43 44; do
  for recipe in S_BASE S_ROW S_BLV S_ROW_BLV; do
    if [ "$recipe" = "S_BLV" ] || [ "$recipe" = "S_ROW_BLV" ]; then
      [ -f "$CORE/class_freq.json" ] || fail "class_freq.json missing before $recipe"
    fi
    train_one "$recipe" "$seed"
    eval_one "$recipe" "$seed"
  done
done
echo "DONE: clean core queue finished $(date '+%F %T')"
