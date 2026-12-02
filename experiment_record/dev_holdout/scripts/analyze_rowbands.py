#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ROW mechanism analysis (P1, inference-only; no training).

Three modes, all on a dev holdout scene (never Moon_3/5/7):

  bands      per-row-band (8 horizontal bands) per-class IoU + crater recall.
             ROW's design predicts the C-vs-B gain concentrates in the upper
             (far) bands where craters live.
  instances  per-GT-crater-instance IoU (connected components of the crater
             class, area >= --min-area) with centroid + row band. NOTE: frames
             are not independent samples of physical craters; this is a
             per-instance proxy, to be aggregated carefully in the paper.
  shift      vertical-translation stress test: translate image and GT by
             dy in {-128,-64,0,+64,+128} (reflect padding) and recompute
             pooled mIoU. Because RowHeightAttn applies a bias as a function
             of the row coordinate inside each 512 window, a model that relies
             on absolute vertical position should degrade more under shift.

Outputs one JSON (+ npz hist) per checkpoint into --out-dir.

Usage (stock env NOT needed; use lusnar env):
  python analyze_rowbands.py --checkpoint <ckpt> --scene Moon_6 \
      --label M_ROW_s42_b24 --out-dir results/mechanism --modes bands,instances,shift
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
DEV = SCRIPT.parents[1]
ROOT = DEV.parents[1]
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import NUM_CLASSES, ensure_mmcv_stub, sliding_window_logits  # noqa: E402
from lusnar_oneshot_opensource import load_model, imread_bgr, load_gt_official  # noqa: E402

ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")

TZ = ZoneInfo("Asia/Shanghai")
CROP, STRIDE = 512, 256
N_BANDS = 8
EN_NAMES = ("regolith", "rock", "crater", "mountain", "sky")
CRATER = 2


def predict_mask(net, img, device, row):
    logits = sliding_window_logits(net, img, device, crop=CROP, stride=STRIDE, row_attn=row)
    return logits.argmax(0).cpu().numpy().astype(np.uint8)


def iou_from_hist(hist):
    out = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        tp = hist[c, c]
        den = hist[c, :].sum() + hist[:, c].sum() - tp
        if den > 0:
            out[c] = tp / den
    return out


def band_of(y, h):
    return min(N_BANDS - 1, int(N_BANDS * y / max(1, h)))


def instance_metrics(gt, pred, min_area):
    comp_n, labels, stats, cents = cv2.connectedComponentsWithStats(
        (gt == CRATER).astype(np.uint8), 8)
    items = []
    for i in range(1, comp_n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, w, h = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                      stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        g = labels[y:y + h, x:x + w] == i
        p = pred[y:y + h, x:x + w] == CRATER
        inter = np.logical_and(g, p).sum()
        union = np.logical_or(g, p).sum()
        items.append({
            "area": area,
            "cx": float(cents[i][0]), "cy": float(cents[i][1]),
            "band": band_of(float(cents[i][1]), gt.shape[0]),
            "iou": float(inter / union) if union else None,
            "hit": bool(inter > 0),
        })
    return items


def shift_image(img, gt, dy):
    if dy == 0:
        return img, gt
    h, w = img.shape[:2]
    M = np.float32([[1, 0, 0], [0, 1, dy]])
    img2 = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)
    gt2 = cv2.warpAffine(gt, M, (w, h), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REFLECT_101,
                         borderValue=255)
    return img2, gt2


def run_rank(rank, imgs, args, gt_dir):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    net, row, _ = load_model(Path(args["checkpoint"]), ROOT, device)
    modes = set(args["modes"])
    band_hist = np.zeros((N_BANDS, NUM_CLASSES, NUM_CLASSES), np.int64)
    inst = []
    shifts = {}
    for dy in args["shifts"]:
        shifts[str(dy)] = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    t0 = time.time()
    n = len(imgs)
    for k, ip in enumerate(imgs):
        gt = load_gt_official(gt_dir / ip.name)
        img = imread_bgr(ip)
        if "bands" in modes or "instances" in modes:
            pred = predict_mask(net, img, device, row)
            valid = gt < NUM_CLASSES
            if "bands" in modes:
                h = gt.shape[0]
                for b in range(N_BANDS):
                    y0, y1 = b * h // N_BANDS, (b + 1) * h // N_BANDS
                    v = valid[y0:y1]
                    np.add.at(band_hist[b], (gt[y0:y1][v].astype(np.int64),
                                             pred[y0:y1][v].astype(np.int64)), 1)
            if "instances" in modes:
                inst.extend(instance_metrics(gt, pred, args["min_area"]))
        if "shift" in modes and (args["shift_limit"] <= 0 or k < args["shift_limit"]):
            for dy in args["shifts"]:
                img2, gt2 = shift_image(img, gt, dy)
                pred2 = predict_mask(net, img2, device, row)
                valid2 = gt2 < NUM_CLASSES
                np.add.at(shifts[str(dy)], (gt2[valid2].astype(np.int64),
                                            pred2[valid2].astype(np.int64)), 1)
        if (k + 1) % 50 == 0 or k + 1 == n:
            print(f"[gpu{rank}] {k+1}/{n} elapsed={time.time()-t0:.0f}s", flush=True)
    return {
        "band_hist": band_hist.tolist(),
        "instances": inst,
        "shift_hists": {k: v.tolist() for k, v in shifts.items()},
        "n": n,
        "sec": time.time() - t0,
    }


def child(rank, chunk, args, gt_dir, q):
    q.put(run_rank(rank, chunk, args, gt_dir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scene", default="Moon_6")
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", default=str(DEV / "results" / "mechanism"))
    ap.add_argument("--modes", default="bands,instances,shift")
    ap.add_argument("--shifts", default="-128,-64,0,64,128")
    ap.add_argument("--shift-limit", type=int, default=200,
                    help="first N images for the shift test (0 = all)")
    ap.add_argument("--min-area", type=int, default=300)
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    scene_dir = ROOT / "official_split_compare" / "data" / "train" / args.scene
    images = sorted((scene_dir / "color").glob("*.png"))
    if args.limit:
        images = images[:args.limit]
    gt_dir = scene_dir / "label"
    n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_gpu = max(1, min(args.gpus, n_avail, 2)) if n_avail else 1
    a = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "modes": [m for m in args.modes.split(",") if m],
        "shifts": [int(s) for s in args.shifts.split(",") if s.strip()],
        "shift_limit": args.shift_limit,
        "min_area": args.min_area,
    }
    print({"phase": "start", "scene": args.scene, "n": len(images), "gpus": n_gpu,
           "modes": a["modes"]}, flush=True)
    if n_gpu == 1:
        parts = [run_rank(0, images, a, gt_dir)]
    else:
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = [ctx.Process(target=child, args=(r, images[r::n_gpu], a, gt_dir, q))
                 for r in range(n_gpu)]
        for p in procs:
            p.start()
        got = [q.get() for _ in procs]
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker failed exit={p.exitcode}")
        parts = got

    band_hist = sum(np.asarray(p["band_hist"], np.int64) for p in parts)
    instances = [x for p in parts for x in p["instances"]]
    shift_hists = {}
    for p in parts:
        for k, v in p["shift_hists"].items():
            shift_hists[k] = shift_hists.get(k, 0) + np.asarray(v, np.int64)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": a["checkpoint"],
        "label": args.label,
        "scene": args.scene,
        "n_images": len(images),
        "n_gpu": n_gpu,
        "protocol": {"crop": CROP, "stride": STRIDE, "scale": 1.0},
        "n_bands": N_BANDS,
        "min_area": args.min_area,
    }
    if "bands" in a["modes"]:
        bands = []
        for b in range(N_BANDS):
            ious = iou_from_hist(band_hist[b])
            gt_cr = int(band_hist[b][CRATER, :].sum())
            tp_cr = int(band_hist[b][CRATER, CRATER])
            bands.append({
                "band": b,
                "per_class_IoU": {EN_NAMES[c]: (None if np.isnan(ious[c]) else float(ious[c]))
                                  for c in range(NUM_CLASSES)},
                "crater_recall": (tp_cr / gt_cr) if gt_cr else None,
                "gt_crater_px": gt_cr,
            })
        out["bands"] = bands
        np.save(out_dir / f"bands_hist_{args.label or 'ckpt'}.npy", band_hist)
    if "instances" in a["modes"]:
        ious = [x["iou"] for x in instances if x["iou"] is not None]
        out["instances_summary"] = {
            "n_instances": len(instances),
            "mean_iou": float(np.mean(ious)) if ious else None,
            "median_iou": float(np.median(ious)) if ious else None,
            "frac_iou_ge_0.5": float(np.mean([i >= 0.5 for i in ious])) if ious else None,
            "frac_any_overlap": float(np.mean([x["hit"] for x in instances])) if instances else None,
        }
        out["instances"] = instances
    if "shift" in a["modes"]:
        out["shift"] = {}
        for k, h in shift_hists.items():
            ious = iou_from_hist(h)
            present = [c for c in range(NUM_CLASSES) if h[c, :].sum() > 0]
            out["shift"][k] = {
                "pooled_mIoU": float(np.mean([ious[c] for c in present])),
                "per_class_IoU": {EN_NAMES[c]: (None if np.isnan(ious[c]) else float(ious[c]))
                                  for c in range(NUM_CLASSES)},
            }
        out["shift_limit"] = args.shift_limit

    tag = (args.label or Path(a["checkpoint"]).parent.name)
    path = out_dir / f"mechanism_{args.scene.lower()}_{tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print({"phase": "done", "json": str(path)}, flush=True)


if __name__ == "__main__":
    main()
