#!/bin/bash
# P0.4 inference, then P1 R1 / conditional R2 / R3. Preregistration is required.
# Does not start P3, P4, or R4.
set -euo pipefail
export TZ=Asia/Shanghai
ROOT=/mnt/data/LuSNAR_Seg
PAPER=$ROOT/official_split_compare
PS=$PAPER/protocol_study
PY_STOCK=/home/cui/miniconda3/envs/lusnar_stock/bin/python
PY_PORT=/home/cui/miniconda3/envs/lusnar/bin/python
PORT=29694
ANCHOR=0.8972790910453667
LOG=$PS/logs/queue.log

mkdir -p "$PS/logs" "$PS/results" "$PS/preds" "$PS/lists" "$PS/work_dirs"
cd "$ROOT"
echo $$ > "$PS/logs/queue.pid"
test -f "$PS/PREREGISTRATION_v1.md"
echo "QUEUE start $(date '+%F %T') pid=$$"

xid_now() {
  journalctl -k -b --no-pager -g 'Xid|fallen off' 2>/dev/null | grep -Ev 'No entries|^--' || true
}
XID0=$(xid_now)
printf '%s\n' "$XID0" > "$PS/logs/xid_baseline.txt"
fail() { echo "FAILED: $*"; exit 1; }

gpus_ready() {
  local m ok=1
  while read -r m; do
    m=${m// /}
    [ -n "$m" ] || continue
    [ "$m" -ge 26000 ] || ok=0
  done < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null)
  [ "$ok" = "1" ] || return 1
  # Another project's compute job counts as busy even when free memory still looks large.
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

dump_one() {
  local tag=$1 ckpt=$2 py=$3
  if [ -f "$PS/preds/${tag}.done" ]; then
    echo "SKIP dump $tag"
    return 0
  fi
  wait_resources
  echo "START dump $tag $(date '+%F %T')"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$PAPER/stock_repro:$ROOT/tools/portable:$PAPER/scripts" PYTHONUNBUFFERED=1 \
    "$py" -u "$PS/scripts/dump_preds.py" \
      --tag "$tag" --checkpoint "$ckpt" --out-dir "$PS/preds" --gpu 0 \
      >> "$PS/logs/dump_${tag}.log" 2>&1 || fail "dump $tag"
}

train_stock_cfg() {
  local name=$1 cfg=$2
  local wd="$PS/work_dirs/$name"
  if [ -f "$wd/iter_20000.pth" ]; then
    echo "SKIP train $name"
    return 0
  fi
  wait_resources
  clean_caches
  wait_resources
  echo "START train $name $(date '+%F %T')"
  sudo -n -u cui mkdir -p "$wd"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$PAPER/stock_repro:$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
    "$PY_STOCK" -u -m torch.distributed.run --nproc_per_node=2 \
      --master_addr 127.0.0.1 --master_port "$PORT" \
      "$PAPER/stock_repro/scripts/train.py" "$cfg" \
      --work-dir "$wd" \
      --cfg-options \
        train_cfg.max_iters=20000 \
        train_dataloader.batch_size=24 \
        train_dataloader.num_workers=6 \
        param_scheduler.1.end=20000 \
        default_hooks.checkpoint.interval=1000 \
      --amp \
      --launcher pytorch \
      >> "$PS/logs/${name}.log" 2>&1 || fail "train $name"
  [ -f "$wd/iter_20000.pth" ] || fail "$name missing iter_20000.pth"
  echo "TRAIN_OK $name $(date '+%F %T')"
}

eval_stock_cfg() {
  local name=$1 cfg=$2
  local out="$PS/results/$name"
  if compgen -G "$out/stock_split_eval_*.json" > /dev/null; then
    echo "SKIP eval $name"
    return 0
  fi
  wait_resources
  echo "EVAL $name $(date '+%F %T')"
  sudo -n -u cui mkdir -p "$out"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$PAPER/stock_repro:$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
    "$PY_STOCK" -u "$PAPER/stock_repro/scripts/eval_stock_split.py" \
      --checkpoint "$PS/work_dirs/$name/iter_20000.pth" \
      --config "$cfg" \
      --out-dir "$out" \
      --data-root "$PAPER/data" \
      --gpus 2 \
      >> "$PS/logs/eval_${name}.log" 2>&1 || fail "eval $name"
  local score
  score=$(python3 -c "import json,glob; p=sorted(glob.glob('$out/stock_split_eval_*.json'))[-1]; print(json.load(open(p))['pooled_overall_mIoU'])")
  echo "SCORE $name $score"
}

dump_one base42 "$PAPER/core_clean/work_dirs/train_S_BASE_20k_core_s42_b24/last.pth" "$PY_PORT"
dump_one base43 "$PAPER/core_clean/work_dirs/train_S_BASE_20k_core_s43_b24/last.pth" "$PY_PORT"
dump_one base44 "$PAPER/core_clean/work_dirs/train_S_BASE_20k_core_s44_b24/last.pth" "$PY_PORT"
dump_one stock "$PAPER/stock_repro/work_dirs/segformer_b2_stock_20k/iter_20000.pth" "$PY_STOCK"

R1_CFG=$PS/configs/segformer_b2_stock_nophoto_20k.py
R2_CFG=$PS/configs/segformer_b2_stock_nophoto_nodrop_20k.py
grep -q "type='PhotoMetricDistortion'" "$R1_CFG" && fail "R1 config still has photometric"
grep -q "type='PhotoMetricDistortion'" "$R2_CFG" && fail "R2 config still has photometric"

train_stock_cfg r1_stock_nophoto_s42 "$R1_CFG"
eval_stock_cfg r1_stock_nophoto_s42 "$R1_CFG"
R1_SCORE=$(python3 -c "import json,glob; p=sorted(glob.glob('$PS/results/r1_stock_nophoto_s42/stock_split_eval_*.json'))[-1]; print(json.load(open(p))['pooled_overall_mIoU'])")
if python3 - << PY
anchor = float("$ANCHOR")
score = float("$R1_SCORE")
delta = score - anchor
print(f"R1_DELTA {delta:.6f}")
open("$PS/results/r1_decision.txt","w").write(f"score={score}\ndelta={delta}\n")
raise SystemExit(0 if delta < 0.02 else 10)
PY
then
  train_stock_cfg r2_stock_nophoto_nodrop_s42 "$R2_CFG"
  eval_stock_cfg r2_stock_nophoto_nodrop_s42 "$R2_CFG"
else
  rc=$?
  [ "$rc" -eq 10 ] || fail "R1 decision exit $rc"
  echo "SKIP R2 gain>=0.02"
fi

R3_WD=$PS/work_dirs/r3_rgb_norm_s42
if [ ! -f "$R3_WD/last.pth" ]; then
  wait_resources
  clean_caches
  wait_resources
  echo "START train r3_rgb_norm_s42 $(date '+%F %T')"
  sudo -n -u cui mkdir -p "$R3_WD"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$ROOT/tools/portable" PYTHONUNBUFFERED=1 \
    "$PY_PORT" -u -m torch.distributed.run --nproc_per_node=2 \
      --master_addr 127.0.0.1 --master_port "$PORT" \
      "$PAPER/gap_train/scripts/train_factor.py" \
      --recipe S_BASE --factor rgb_norm --run-name r3_rgb_norm_s42 --seed 42 \
      --iters 20000 --batch 24 --workers 6 --amp bf16 --crop 512 --lr 6e-5 \
      --val-every 1000 --log-every 50 --no-val \
      --train-scenes 1,2,4,6,8,9 \
      --project-root "$PS" \
      --data-root "$PAPER/data" \
      --list-dir "$PS/lists" \
      --train-subdir train \
      --pretrain "$ROOT/pretrained/mit_b2_20220624-66e8bf70.pth" \
      >> "$PS/logs/r3_rgb_norm_s42.log" 2>&1 || fail "train r3"
fi
sudo -n -u cui "$PY_PORT" -c "import torch; ck=torch.load('$R3_WD/last.pth', map_location='cpu', weights_only=False); assert int(ck.get('iter') or 0)==20000; assert ck.get('recipe')=='S_BASE'; assert ck.get('factor')=='rgb_norm'" \
  || fail "r3 checkpoint fields"
if grep -Eq 'Moon_(3|5|7)/' "$PS/lists/train_scenes.txt"; then
  fail "r3 train list contains an official test scene"
fi
echo "TRAIN_OK r3_rgb_norm_s42 $(date '+%F %T')"
if ! compgen -G "$PS/results/official_F_rgb_norm_s42_*.json" > /dev/null; then
  wait_resources
  echo "EVAL r3_rgb_norm_s42 $(date '+%F %T')"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH="$ROOT/tools/portable:$PAPER/scripts" PYTHONUNBUFFERED=1 \
    "$PY_PORT" -u "$PAPER/scripts/eval_official_single.py" \
      --checkpoint "$R3_WD/last.pth" \
      --label F_rgb_norm_s42 \
      --out-dir "$PS/results" \
      --data-root "$PAPER/data" \
      --project-root "$ROOT" \
      --gpus 2 --keep-hist \
      >> "$PS/logs/eval_r3_portable.log" 2>&1 || fail "eval r3 portable"
fi
if ! compgen -G "$PS/results/F_rgb_norm__*.json" > /dev/null; then
  wait_resources
  echo "EVAL r3 stock-slide $(date '+%F %T')"
  sudo -n -u cui env HOME=/home/cui PYTHONUNBUFFERED=1 \
    "$PY_PORT" -u "$PAPER/gap_infer/scripts/cross_eval.py" \
      --family portable --protocols stock_slide_fp32 \
      --checkpoint "$R3_WD/last.pth" \
      --tag-prefix F_rgb_norm__ --gpus 2 \
      --out-dir "$PS/results" \
      >> "$PS/logs/eval_r3_stock_slide.log" 2>&1 || fail "eval r3 stock slide"
fi
echo "SCORE r3_rgb_norm_s42 $(python3 -c "import json,glob; p=sorted(glob.glob('$PS/results/official_F_rgb_norm_s42_*.json'))[-1]; print(json.load(open(p))['pooled_overall_mIoU'])")"
echo "DONE: P0.4 R1 R2-rule R3 finished $(date '+%F %T')"
