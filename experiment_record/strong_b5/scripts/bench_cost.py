#!/usr/bin/env python3
"""Parameter count, one 512-window latency, and peak memory.

This run shares the GPUs with the core S_* queue, so latency and peak
memory are marked preliminary. Parameter counts do not depend on that.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import torch

ROOT = Path("/mnt/data/LuSNAR_Seg")
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import (  # noqa: E402
    RowHeightAttn,
    _forward_logits,
    _preprocess_bgr,
    build_segformer,
    ensure_mmcv_stub,
    sliding_window_logits,
)

ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")

OUT = ROOT / "official_split_compare/strong_b5/results/cost_preliminary_shared.json"
IMAGE = ROOT / "official_split_compare/data/train/Moon_1/color/1693274726126762752.png"
PRE_B2 = ROOT / "pretrained/mit_b2_20220624-66e8bf70.pth"
PRE_B5 = ROOT / "pretrained/mit_b5_20220624-658746d9.pth"
FRACTION = 0.35
WARMUP = 10
REPEAT = 30


def count(module):
    return int(sum(p.numel() for p in module.parameters()))


def time_window(net, row, device):
    img = np.zeros((512, 512, 3), np.uint8)
    batch = _preprocess_bgr(img).unsqueeze(0).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(WARMUP):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _forward_logits(net, batch, row_attn=row)
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(REPEAT):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _forward_logits(net, batch, row_attn=row)
        torch.cuda.synchronize(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return {
        "n": REPEAT,
        "median_ms": samples[len(samples) // 2],
        "mean_ms": float(sum(samples) / len(samples)),
        "min_ms": samples[0],
        "max_ms": samples[-1],
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
    }


def time_image(net, row, device, image):
    bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"unreadable {image}")
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    logits = sliding_window_logits(net, bgr, device, crop=512, stride=256, row_attn=row)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return {
        "image": str(image),
        "height": int(bgr.shape[0]),
        "width": int(bgr.shape[1]),
        "elapsed_s": elapsed,
        "logits_shape": list(logits.shape),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
        "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
    }


def bench_one(name, variant, pretrain, with_row, device):
    net = build_segformer(pretrain, variant).to(device).eval()
    row = RowHeightAttn().to(device).eval() if with_row else None
    row_n = count(row) if row is not None else 0
    record = {
        "name": name,
        "variant": variant,
        "pretrain": str(pretrain),
        "params_backbone_and_head": count(net),
        "params_row": row_n,
        "params_total": count(net) + row_n,
    }
    with torch.inference_mode():
        record["window_512_bf16"] = time_window(net, row, device)
        record["image_slide_512_256"] = time_image(net, row, device, IMAGE)
    del net, row
    torch.cuda.empty_cache()
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--contention", default="core S_BASE seed 44 DDP was resident on both GPUs; latency and peak memory are preliminary")
    ap.add_argument("--paper-number", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(FRACTION, device)
    torch.backends.cudnn.benchmark = True
    started = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        bench_one("portable_b2_s_base", "b2", PRE_B2, False, device),
        bench_one("portable_b2_s_row", "b2", PRE_B2, True, device),
        bench_one("portable_b5", "b5", PRE_B5, False, device),
    ]
    payload = {
        "created_at": started,
        "timezone": "Asia/Shanghai",
        "device": torch.cuda.get_device_name(device),
        "mem_fraction": FRACTION,
        "contention": args.contention,
        "paper_number": bool(args.paper_number),
        "protocol": "bf16, one 512x512 window, and one 512/256 slide over a 1024x1024 train image",
        "models": rows,
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({m["name"]: {"params": m["params_total"], "window_ms": m["window_512_bf16"]["median_ms"], "slide_s": m["image_slide_512_256"]["elapsed_s"], "peak_mib": m["window_512_bf16"]["peak_allocated_mib"]} for m in rows}, indent=2))
    print("wrote", dest)


if __name__ == "__main__":
    main()
