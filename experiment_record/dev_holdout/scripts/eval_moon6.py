#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Moon_6 holdout evaluation for the dev-holdout ablation matrix.

Protocol (stable-tier addendum §7, frozen before any run):
  PRIMARY   single-scale sliding-window (scale 1.0, crop 512, stride 256).
  Metrics   pooled per-class IoU over all 1102 Moon_6 images + pooled mIoU (mean IoU
            over classes present in the pooled GT — all 5 classes are present in Moon_6).
  NEVER     touches Moon_3/5/7; never writes outside dev_holdout/results/.
  C0/I1a    are NOT computed here (TTA tuning on holdout is out of dev scope).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import torch

SCRIPT = Path(__file__).resolve()
DEV = SCRIPT.parents[1]                    # official_split_compare/dev_holdout
ROOT = DEV.parents[1]                     # LuSNAR_Seg
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import NUM_CLASSES, ensure_mmcv_stub, sliding_window_logits  # noqa: E402
from lusnar_oneshot_opensource import load_model, imread_bgr, load_gt_official  # noqa: E402

ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")

TZ = ZoneInfo("Asia/Shanghai")
SCENE_DIR = ROOT / "official_split_compare" / "data" / "train" / "Moon_6"
CROP, STRIDE = 512, 256
EN_NAMES = ("regolith", "rock", "crater", "mountain", "sky")


def iou_per_class(hist):
    ious = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        tp = hist[c, c]
        denom = hist[c, :].sum() + hist[:, c].sum() - tp
        if denom > 0:
            ious[c] = tp / denom
    return ious


@torch.no_grad()
def predict(net, img_bgr, device, row):
    logits = sliding_window_logits(net, img_bgr, device, crop=CROP, stride=STRIDE, row_attn=row)
    return logits.argmax(0).cpu().numpy().astype(np.uint8)


def run_rank(rank, imgs, ckpt_path, gt_dir):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    net, row, _ = load_model(ckpt_path, ROOT, device)
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    unmapped = 0
    t0 = time.time()
    for i, ip in enumerate(imgs):
        pred = predict(net, imread_bgr(ip), device, row)
        gt = load_gt_official(gt_dir / ip.name)
        valid = gt < NUM_CLASSES
        unmapped += int((~valid).sum())
        np.add.at(hist, (gt[valid].astype(np.int64), pred[valid].astype(np.int64)), 1)
        if (i + 1) % 50 == 0 or i + 1 == len(imgs):
            print(f"[gpu{rank}] {i+1}/{len(imgs)} elapsed={time.time()-t0:.0f}s", flush=True)
    return hist, unmapped, time.time() - t0


def eval_child(rank, chunk, ckpt_path, gt_dir, q):
    """Spawn worker entry point (must be module-level so it can be pickled)."""
    h, u, t = run_rank(rank, chunk, ckpt_path, gt_dir)
    q.put((h.tolist(), u, t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", default=str(DEV / "results"))
    ap.add_argument("--label", default="", help="arm/seed label for the report")
    ap.add_argument("--gpus", type=int, default=2)
    args = ap.parse_args()

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    ckpt_path = Path(args.checkpoint).resolve()
    images = sorted((SCENE_DIR / "color").glob("*.png"))
    gt_dir = SCENE_DIR / "label"
    n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_gpu = max(1, min(args.gpus, n_avail, 2)) if n_avail else 1
    print({"phase": "start", "n_images": len(images), "gpus": n_gpu}, flush=True)

    if n_gpu == 1:
        parts = [run_rank(0, images, ckpt_path, gt_dir)]
    else:
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")

        q = ctx.Queue()
        procs = [
            ctx.Process(target=eval_child, args=(r, images[r::n_gpu], ckpt_path, gt_dir, q))
            for r in range(n_gpu)
        ]
        for p in procs:
            p.start()
        got = [q.get() for _ in procs]
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker failed exit={p.exitcode}")
        parts = [(np.asarray(h, np.int64), u, t) for h, u, t in got]

    hist = sum(p[0] for p in parts)
    unmapped = sum(p[1] for p in parts)
    wall = max(p[2] for p in parts)
    ious = iou_per_class(hist)
    present = [c for c in range(NUM_CLASSES) if hist[c, :].sum() > 0]
    miou = float(np.mean([ious[c] for c in present])) if present else None

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    summary = {
        "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "role": "dev-holdout (Moon_6) model selection only; never for competition submission",
        "label": args.label,
        "checkpoint": str(ckpt_path),
        "ckpt_iter": ckpt.get("iter"),
        "scene": "Moon_6",
        "n_images": len(images),
        "primary_protocol": "single_scale",
        "pooled_mIoU": miou,
        "pooled_mIoU_percent": (100.0 * miou) if miou is not None else None,
        "pooled_per_class_IoU": {EN_NAMES[c]: (None if np.isnan(ious[c]) else float(ious[c])) for c in range(NUM_CLASSES)},
        "gt_pixels": {EN_NAMES[c]: int(hist[c, :].sum()) for c in range(NUM_CLASSES)},
        "unmapped_gt_pixels": int(unmapped),
        "present_classes": [EN_NAMES[c] for c in present],
        "inference": {"crop": CROP, "stride": STRIDE, "scale": 1.0, "row_attn": True},
        "wall_s": round(float(wall), 1),
        "gpus": n_gpu,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (args.label or ckpt_path.parent.name).replace("/", "_")
    (out_dir / f"moon6_eval_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(out_dir / f"moon6_eval_{tag}_hist.npy", hist)
    print({"phase": "done", "pooled_mIoU": miou,
           "pooled_percent": (100.0 * miou) if miou is not None else None}, flush=True)
    print(json.dumps(summary["pooled_per_class_IoU"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
