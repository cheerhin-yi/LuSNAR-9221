#!/bin/bash
# R4: seeds 43 and 44 of the retained stock-like recipe (R1, no photometric).
# Does not change the seed-42 result and does not start P3 or P4.
set -euo pipefail
export TZ=Asia/Shanghai
ROOT=/mnt/data/LuSNAR_Seg
PAPER=$ROOT/official_split_compare
PS=$PAPER/protocol_study
PY_STOCK=/home/cui/miniconda3/envs/lusnar_stock/bin/python
CFG=$PS/configs/segformer_b2_stock_nophoto_20k.py
PORT=29694
LOG=$PS/logs/queue_r4.log

mkdir -p "$PS/logs" "$PS/results" "$PS/work_dirs"
cd "$ROOT"
echo $$ > "$PS/logs/queue_r4.pid"
test -f "$PS/PREREGISTRATION_v1.md"
grep -q "type='PhotoMetricDistortion'" "$CFG" && { echo "FAILED: R1 config regained photometric"; exit 1; }
echo "QUEUE r4 start $(date '+%F %T') pid=$$"

xid_now() {
  journalctl -k -b --no-pager -g 'Xid|fallen off' 2>/dev/null | grep -Ev 'No entries|^--' || true
}
XID0=$(xid_now)
fail() { echo "FAILED: $*"; exit 1; }

gpus_ready() {
  local m ok=1
  while read -r m; do
    m=${m// /}
    [ -n "$m" ] || continue
    [ "$m" -ge 26000 ] || ok=0
  done < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  [ "$ok" = "1" ] || return 1
  if nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits 2>/dev/null | awk '{if ($1+0 > 800) f=1} END {exit !f}'; then
    return 1
  fi
  return 0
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
  echo "cache clean begin $(date '+%F %T')"
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  echo "cache clean done $(date '+%F %T')"
}

for seed in 43 44; do
  name="r4_stock_nophoto_s${seed}"
  wd="$PS/work_dirs/$name"
  if [ ! -f "$wd/iter_20000.pth" ]; then
    wait_resources
    clean_caches
    wait_resources
    echo "START train $name $(date '+%F %T')"
    sudo -n -u cui mkdir -p "$wd"
    sudo -n -u cui env HOME=/home/cui PYTHONPATH="$PAPER/stock_repro:$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
      "$PY_STOCK" -u -m torch.distributed.run --nproc_per_node=2 \
        --master_addr 127.0.0.1 --master_port "$PORT" \
        "$PAPER/stock_repro/scripts/train.py" "$CFG" \
        --work-dir "$wd" \
        --cfg-options \
          randomness.seed="$seed" \
          train_cfg.max_iters=20000 \
          train_dataloader.batch_size=24 \
          train_dataloader.num_workers=6 \
          param_scheduler.1.end=20000 \
          default_hooks.checkpoint.interval=1000 \
        --amp \
        --launcher pytorch \
        >> "$PS/logs/${name}.log" 2>&1 || fail "train $name"
  else
    echo "SKIP train $name"
  fi
  [ -f "$wd/iter_20000.pth" ] || fail "$name missing iter_20000.pth"
  echo "TRAIN_OK $name $(date '+%F %T')"
  out="$PS/results/$name"
  if ! compgen -G "$out/stock_split_eval_*.json" > /dev/null; then
    wait_resources
    echo "EVAL $name $(date '+%F %T')"
    sudo -n -u cui mkdir -p "$out"
    sudo -n -u cui env HOME=/home/cui PYTHONPATH="$PAPER/stock_repro:$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
      "$PY_STOCK" -u "$PAPER/stock_repro/scripts/eval_stock_split.py" \
        --checkpoint "$wd/iter_20000.pth" \
        --config "$CFG" \
        --out-dir "$out" \
        --data-root "$PAPER/data" \
        --gpus 2 \
        >> "$PS/logs/eval_${name}.log" 2>&1 || fail "eval $name"
  else
    echo "SKIP eval $name"
  fi
  score=$(python3 -c "import json,glob; p=sorted(glob.glob('$out/stock_split_eval_*.json'))[-1]; print(json.load(open(p))['pooled_overall_mIoU'])")
  echo "SCORE $name $score"
done
echo "DONE: R4 seeds 43 and 44 finished $(date '+%F %T')"
