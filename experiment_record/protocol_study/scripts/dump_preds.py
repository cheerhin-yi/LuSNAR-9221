#!/usr/bin/env python3
"""Save per-image argmax masks for one existing checkpoint.

Does not train and does not select checkpoints. A pooled-mIoU sanity check
against the already published score must pass before the memmap is kept.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/data/LuSNAR_Seg")
PAPER = ROOT / "official_split_compare"
sys.path.insert(0, str(ROOT / "tools" / "portable"))
sys.path.insert(0, str(PAPER / "stock_repro"))
sys.path.insert(0, str(PAPER / "stock_repro" / "scripts"))
sys.path.insert(0, str(PAPER / "scripts"))

from _lusnar_common import NUM_CLASSES  # noqa: E402

EXPECTED = {
    "base42": 0.9345041290088238,
    "base43": 0.9340229259205424,
    "base44": 0.9364720299616165,
    "stock": 0.8972790910453667,
}


def miou(hist: np.ndarray) -> float:
    acc = np.diag(hist).astype(np.float64)
    denom = hist.sum(1) + hist.sum(0) - acc
    iou = np.divide(acc, denom, out=np.full(hist.shape[0], np.nan), where=denom > 0)
    return float(np.nanmean(iou))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(EXPECTED))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    done = out / f"{args.tag}.done"
    if done.is_file():
        print(f"SKIP dump {args.tag}", flush=True)
        return

    if args.tag == "stock":
        import torch
        from eval_stock_split import list_items, load_gt_official, sliding_window_logits
        from mmseg.apis import init_model

        device = torch.device(f"cuda:{args.gpu}")
        cfg = str(PAPER / "stock_repro" / "configs" / "segformer_b2_lusnar_stock_20k.py")
        model = init_model(cfg, checkpoint=args.checkpoint, device=str(device))
        model.eval()

        def predict(path):
            import cv2
            logits = sliding_window_logits(model, cv2.imread(str(path)), device)
            return logits.argmax(0).cpu().numpy().astype(np.uint8)
    else:
        import torch
        from _lusnar_common import ensure_mmcv_stub, sliding_window_logits
        from lusnar_oneshot_opensource import imread_bgr, load_gt_official, load_model
        from eval_stock_split import list_items

        ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")
        device = torch.device(f"cuda:{args.gpu}")
        net, row, _ = load_model(Path(args.checkpoint), ROOT, device)

        def predict(path):
            logits = sliding_window_logits(
                net, imread_bgr(path), device, crop=512, stride=256, row_attn=row
            )
            return logits.argmax(0).cpu().numpy().astype(np.uint8)

    items = list_items(PAPER / "data", 0)
    flat = [(scene, p) for scene, paths in items for p in paths]
    n = len(flat)
    if n != 4455:
        raise SystemExit(f"{args.tag} image count {n}, expected 4455")
    sample = predict(flat[0][1])
    if sample.shape != (1024, 1024):
        raise SystemExit(f"unexpected pred shape {sample.shape}")
    mm_path = out / f"{args.tag}_pred_u8.dat"
    mm = np.memmap(mm_path, dtype=np.uint8, mode="w+", shape=(n, 1024, 1024))
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    names = []
    mm[0] = sample
    gt0 = load_gt_official((PAPER / "data" / "test" / flat[0][0] / "label" / flat[0][1].name))
    valid = gt0 < NUM_CLASSES
    np.add.at(hist, (gt0[valid].astype(np.int64), sample[valid].astype(np.int64)), 1)
    names.append(f"{flat[0][0]}/{flat[0][1].name}")
    for i, (scene, path) in enumerate(flat[1:], start=1):
        pred = predict(path)
        if pred.shape != (1024, 1024):
            raise SystemExit(f"shape {pred.shape} at {path}")
        mm[i] = pred
        gt = load_gt_official(PAPER / "data" / "test" / scene / "label" / path.name)
        valid = gt < NUM_CLASSES
        np.add.at(hist, (gt[valid].astype(np.int64), pred[valid].astype(np.int64)), 1)
        names.append(f"{scene}/{path.name}")
        if i % 50 == 0:
            print(f"DUMP {args.tag} {i}/{n}", flush=True)
    mm.flush()
    score = miou(hist)
    expect = EXPECTED[args.tag]
    delta = abs(score - expect)
    meta = {
        "tag": args.tag,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "n": n,
        "pooled_mIoU": score,
        "expected": expect,
        "abs_delta": delta,
        "memmap": str(mm_path),
        "shape": [n, 1024, 1024],
    }
    (out / f"{args.tag}_names.json").write_text(json.dumps(names), encoding="utf-8")
    (out / f"{args.tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SCORE dump {args.tag} {score:.10f} delta {delta:.6e}", flush=True)
    if delta > 0.002:
        raise SystemExit(f"SANITY FAIL {args.tag} {score} vs {expect}")
    done.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
