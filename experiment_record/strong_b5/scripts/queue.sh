#!/bin/bash
# SegFormer-B5 clean S_BASE, seeds 42 then 43 then 44.
# Shares the GPUs with the B2 core queue. Memory cap is 0.38 of each card.
# Does not drop caches and does not restart a failed run.
set -uo pipefail
BASE=/mnt/data/LuSNAR_Seg/official_split_compare/strong_b5
PY=/home/cui/miniconda3/envs/lusnar/bin/python
DATA=/mnt/data/LuSNAR_Seg/official_split_compare/data
PRE=/mnt/data/LuSNAR_Seg/pretrained/mit_b5_20220624-658746d9.pth
LOG=$BASE/logs/queue.log
mkdir -p "$BASE/logs" "$BASE/results" "$BASE/lists" "$BASE/work_dirs"
exec >>"$LOG" 2>&1
echo "B5 queue start $(date '+%F %T')"

train_one() {
  local seed=$1
  local run=train_S_BASE_20k_b5_s${seed}
  local ckpt=$BASE/work_dirs/$run/last.pth
  if sudo -n -u cui "$PY" - "$ckpt" << 'PY'
import sys, torch
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    raise SystemExit(1)
ckpt = torch.load(p, map_location="cpu", weights_only=False)
ok = int(ckpt.get("iter", -1)) == 20000 and ckpt.get("recipe") == "S_BASE"
raise SystemExit(0 if ok else 1)
PY
  then
    echo "SKIP train $run already iter 20000 $(date '+%F %T')"
  else
    echo "START B5 S_BASE seed=$seed batch=8 $(date '+%F %T')"
    sudo -n -u cui env HOME=/home/cui PYTHONPATH=/mnt/data/LuSNAR_Seg/tools/portable PYTHONUNBUFFERED=1 \
      "$PY" -u -m torch.distributed.run \
      --nproc_per_node=2 --master_addr 127.0.0.1 --master_port 29691 \
      "$BASE/scripts/train_b5_clean.py" \
      --recipe S_BASE --run-name "$run" --seed "$seed" --iters 20000 \
      --batch 8 --workers 2 --amp bf16 --crop 512 --lr 6e-5 \
      --val-every 1000 --log-every 50 --no-val \
      --train-scenes 1,2,4,6,8,9 \
      --project-root "$BASE" \
      --data-root "$DATA" \
      --list-dir "$BASE/lists" \
      --pretrain "$PRE" \
      --mem-fraction 0.38
    local rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "FAILED: train seed $seed rc=$rc"
      exit "$rc"
    fi
  fi
  local lines bad
  lines=$(wc -l < "$BASE/lists/train_scenes.txt")
  bad=$(grep -c -E 'Moon_3/|Moon_5/|Moon_7/' "$BASE/lists/train_scenes.txt" || true)
  if [[ "$lines" != "8551" || "$bad" != "0" ]]; then
    echo "FAILED: list lines=$lines test_hits=$bad"
    exit 1
  fi
  echo "EVAL B5_S_BASE_s${seed} $(date '+%F %T')"
  sudo -n -u cui env HOME=/home/cui PYTHONPATH=/mnt/data/LuSNAR_Seg/tools/portable PYTHONUNBUFFERED=1 \
    "$PY" -u "$BASE/scripts/eval_b5.py" \
    --checkpoint "$ckpt" \
    --label "B5_S_BASE_s${seed}" \
    --out-dir "$BASE/results" \
    --data-root "$DATA" \
    --project-root /mnt/data/LuSNAR_Seg \
    --gpus 2 --keep-hist
  local erc=$?
  if [[ $erc -ne 0 ]]; then
    echo "FAILED: eval seed $seed rc=$erc"
    exit "$erc"
  fi
  sudo -n -u cui "$PY" - "$BASE/results" "B5_S_BASE_s${seed}" << 'PY'
import json, sys
from pathlib import Path
out, label = Path(sys.argv[1]), sys.argv[2]
files = sorted(out.glob(f"official_{label}_*.json"), key=lambda p: p.stat().st_mtime)
if not files:
    raise SystemExit("no json")
d = json.loads(files[-1].read_text())
print(
    f"SCORE {label} pooled={d['pooled_overall_mIoU']:.6f} "
    f"scene_mean={d['paper_score_scene_mean_mIoU']:.6f} "
    f"n={d['n_images']} json={files[-1]}",
    flush=True,
)
PY
}

for seed in 42 43 44; do
  train_one "$seed"
done
echo "DONE: b5 queue finished $(date '+%F %T')"
