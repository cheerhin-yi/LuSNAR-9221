#!/bin/bash
# One-factor S_BASE trains. Official split, 20k, no validation, last checkpoint.
# Does not select on Moon_3/5/7. Does not edit the live portable trainer.
set -euo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/data/LuSNAR_Seg
GAP=$ROOT/official_split_compare/gap_train
PAPER=$ROOT/official_split_compare
PY=/home/cui/miniconda3/envs/lusnar/bin/python
TRAIN=$GAP/scripts/train_factor.py
PORT=29692
BATCH=24
WORKERS=6
ITERS=20000
LOG=$GAP/logs/queue.log
FACTORS=(poly_lr head_lr10 photometric rgb_norm)

mkdir -p "$GAP/logs" "$GAP/results" "$GAP/lists" "$GAP/work_dirs"
cd "$ROOT"
echo $$ > "$GAP/logs/queue.pid"

echo "QUEUE start $(date '+%F %T') batch=$BATCH pid=$$"

xid_now() {
  journalctl -k -b --no-pager -g 'Xid|fallen off' 2>/dev/null | grep -Ev 'No entries|^--' || true
}
XID0=$(xid_now)
printf '%s\n' "$XID0" > "$GAP/logs/xid_baseline.txt"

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
      [ "$n" -ge 288 ] && fail "resources stayed busy for about 24 hours"
      sleep 300
      continue
    fi
    return 0
  done
}

clean_caches() {
  echo "cache clean begin $(date '+%F %T') cached_kb=$(awk '/^Cached:/ {print $2}' /proc/meminfo)"
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  echo "cache clean done $(date '+%F %T') avail_mb=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)"
}

ckpt_field() {
  sudo -n -u cui "$PY" -c "import torch; ck=torch.load('$1', map_location='cpu', weights_only=False); print(int(ck.get('iter') or 0)); print(ck.get('recipe') or ''); print(ck.get('factor') or '')"
}

train_one() {
  local factor=$1
  local run="train_S_BASE_20k_f${factor}_s42_b${BATCH}"
  local wd="$GAP/work_dirs/$run"
  sudo -n -u cui mkdir -p "$wd"
  local last="$wd/last.pth"
  if [ -f "$last" ]; then
    local it rec fac
    it=$(ckpt_field "$last" | sed -n '1p')
    rec=$(ckpt_field "$last" | sed -n '2p')
    fac=$(ckpt_field "$last" | sed -n '3p')
    if [ "$it" -ge "$ITERS" ] && [ "$rec" = "S_BASE" ] && [ "$fac" = "$factor" ]; then
      echo "SKIP train $run iter=$it"
      return 0
    fi
    fail "$run last.pth exists but is not a finished $factor run (iter=$it recipe=$rec factor=$fac)"
  fi
  wait_resources
  clean_caches
  wait_resources
  echo "START factor=$factor $(date '+%F %T')"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
    "$PY" -u -m torch.distributed.run --nproc_per_node=2 \
      --master_addr 127.0.0.1 --master_port "$PORT" \
      "$TRAIN" \
      --recipe S_BASE --factor "$factor" --run-name "$run" --seed 42 \
      --iters "$ITERS" --batch "$BATCH" --workers "$WORKERS" --amp bf16 --crop 512 --lr 6e-5 \
      --val-every 1000 --log-every 50 --no-val \
      --train-scenes "1,2,4,6,8,9" \
      --project-root "$GAP" --data-root "$PAPER/data" \
      --list-dir "$GAP/lists" --train-subdir train \
      --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
      >> "$GAP/logs/${run}.log" 2>&1 < /dev/null || fail "$run train failed"
  local it rec fac n
  it=$(ckpt_field "$last" | sed -n '1p')
  rec=$(ckpt_field "$last" | sed -n '2p')
  fac=$(ckpt_field "$last" | sed -n '3p')
  [ "$it" = "$ITERS" ] || fail "$run last.pth iter=$it"
  [ "$rec" = "S_BASE" ] || fail "$run recipe=$rec"
  [ "$fac" = "$factor" ] || fail "$run factor=$fac"
  if grep -Eq 'Moon_(3|5|7)/' "$GAP/lists/train_scenes.txt"; then
    fail "$run train list contains an official test scene"
  fi
  n=$(wc -l < "$GAP/lists/train_scenes.txt")
  [ "$n" = "8551" ] || fail "$run train list has $n lines, expected 8551"
  echo "TRAIN_OK $run list_lines=$n $(date '+%F %T')"
}

eval_one() {
  local factor=$1
  local run="train_S_BASE_20k_f${factor}_s42_b${BATCH}"
  local label="F_${factor}_s42"
  if compgen -G "$GAP/results/official_${label}_*.json" > /dev/null; then
    echo "SKIP eval $label"
  else
    wait_resources
    echo "EVAL $label $(date '+%F %T')"
    sudo -n -u cui env HOME=/home/cui PYTHONPATH="$ROOT/tools/portable:$PAPER/scripts" PYTHONUNBUFFERED=1 \
      "$PY" -u "$PAPER/scripts/eval_official_single.py" \
        --checkpoint "$GAP/work_dirs/$run/last.pth" \
        --label "$label" \
        --out-dir "$GAP/results" \
        --data-root "$PAPER/data" \
        --project-root "$ROOT" \
        --gpus 2 \
        --keep-hist \
        >> "$GAP/logs/eval_${label}.log" 2>&1 < /dev/null || fail "$label eval failed"
    local score
    score=$(grep -a 'pooled' "$GAP/logs/eval_${label}.log" | tail -n 1 || true)
    echo "SCORE $label $score"
  fi
  if [ "$factor" = "rgb_norm" ]; then
    echo "EVAL rgb_norm under stock RGB slide $(date '+%F %T')"
    sudo -n -u cui env HOME=/home/cui PYTHONUNBUFFERED=1 \
      "$PY" -u "$PAPER/gap_infer/scripts/cross_eval.py" \
        --family portable --protocols stock_slide_fp32 \
        --checkpoint "$GAP/work_dirs/$run/last.pth" \
        --tag-prefix "F_rgb_norm__" --gpus 2 \
        --out-dir "$GAP/results" \
        >> "$GAP/logs/eval_F_rgb_norm_stock_slide.log" 2>&1 < /dev/null || fail "rgb_norm stock-slide eval failed"
  fi
}

for factor in "${FACTORS[@]}"; do
  train_one "$factor"
  eval_one "$factor"
done

echo "DONE: factor queue finished $(date '+%F %T')"
