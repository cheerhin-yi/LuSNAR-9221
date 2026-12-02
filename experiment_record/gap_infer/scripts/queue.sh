#!/bin/bash
# Inference-only attribution. Does not train and does not touch old JSON.
set -euo pipefail
ROOT=/mnt/data/LuSNAR_Seg
GAP=$ROOT/official_split_compare/gap_infer
PY_STOCK=/home/cui/miniconda3/envs/lusnar_stock/bin/python
PY_PORT=/home/cui/miniconda3/envs/lusnar/bin/python
EVAL=$GAP/scripts/cross_eval.py
OUT=$GAP/results
mkdir -p "$GAP/logs" "$OUT"
cd "$ROOT"

echo "QUEUE start $(date '+%F %T')"

run_family() {
  local py="$1"
  local family="$2"
  shift 2
  echo "RUN family=$family $(date '+%F %T')"
  "$py" -u "$EVAL" --family "$family" --gpus 2 --out-dir "$OUT" "$@"
}

sanity() {
  local tag="$1"
  local expect="$2"
  "$PY_PORT" - "$OUT/${tag}.json" "$expect" "$tag" <<'PY'
import json, sys
path, expect, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
got = float(json.load(open(path))["pooled_overall_mIoU"])
n = int(json.load(open(path))["n_images"])
delta = got - expect
print(f"SANITY {tag} got={got:.10f} expect={expect:.10f} delta={delta:+.6f} n={n}")
if n != 4455:
    print(f"FAILED: sanity {tag} n={n}")
    sys.exit(2)
if abs(delta) > 0.002:
    print(f"FAILED: sanity {tag} delta={delta:+.6f}")
    sys.exit(2)
PY
}

run_family "$PY_STOCK" stock
sanity "stock_weights__stock_slide_fp32" "0.8972790910453667"

run_family "$PY_PORT" portable
sanity "portable_weights__portable_slide_bf16" "0.9345041290088238"

# Per-image rows for the other two BASE seeds, reported portable protocol only.
run_family "$PY_PORT" portable \
  --tag-prefix s43__ \
  --protocols portable_slide_bf16 \
  --checkpoint "$ROOT/official_split_compare/core_clean/work_dirs/train_S_BASE_20k_core_s43_b24/last.pth"
run_family "$PY_PORT" portable \
  --tag-prefix s44__ \
  --protocols portable_slide_bf16 \
  --checkpoint "$ROOT/official_split_compare/core_clean/work_dirs/train_S_BASE_20k_core_s44_b24/last.pth"

echo "RUN bootstrap $(date '+%F %T')"
"$PY_PORT" -u "$GAP/scripts/block_bootstrap.py"

echo "DONE: gap inference cross-eval finished $(date '+%F %T')"
