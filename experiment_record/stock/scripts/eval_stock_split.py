#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stock MMSeg SegFormer-B2 evaluation on the paper split (Moon_3/5/7).

Purpose: the "same-ish pipeline, stock recipe" reference row for the official
attribution ladder (stock -> A0 -> B -> C -> E). Must be run inside the isolated
`lusnar_stock` env (torch 2.0.1+cu118 / mmcv 2.1.0 / mmseg 1.2.2); it never
imports the portable trainer and never touches the competition line.

Protocol (identical geometry to the paper split primary protocol):
  single-scale sliding window, scale 1.0, crop 512, stride 256,
  per-image logit averaging, argmax.
Metric: official pooled confusion matrix over Moon_3/5/7 (primary = pooled mIoU),
        plus per-scene mIoU (organizer rule: only classes present in the scene GT).
Labels: official RGB palette -> COLOR_TO_ID (same palette as training).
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
import torch.nn.functional as F

SCRIPT = Path(__file__).resolve()
SR = SCRIPT.parents[1]                      # official_split_compare/stock_repro
PAPER = SR.parent                           # official_split_compare
ROOT = PAPER.parent                         # LuSNAR_Seg
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import COLOR_TO_ID, NUM_CLASSES  # noqa: E402

EN_NAMES = ["regolith", "rock", "crater", "mountain", "sky"]
SCENES = (3, 5, 7)
CROP, STRIDE = 512, 256
TZ = ZoneInfo("Asia/Shanghai")


# ------------------------------------------------------------------ helpers
def load_gt_official(path: Path) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    out = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for color, cid in COLOR_TO_ID.items():
        out[np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)] = cid
    return out


def sliding_window_logits(model, img_bgr, device):
    """9-window logit average at native scale (crop 512 / stride 256)."""
    h, w = img_bgr.shape[:2]
    acc = torch.zeros(NUM_CLASSES, h, w, device=device, dtype=torch.float32)
    cnt = torch.zeros(1, h, w, device=device, dtype=torch.float32)
    ys = list(range(0, max(h - CROP, 0) + 1, STRIDE)) or [0]
    xs = list(range(0, max(w - CROP, 0) + 1, STRIDE)) or [0]
    if ys[-1] != max(0, h - CROP):
        ys.append(max(0, h - CROP))
    if xs[-1] != max(0, w - CROP):
        xs.append(max(0, w - CROP))
    for y0 in ys:
        for x0 in xs:
            patch = img_bgr[y0 : y0 + CROP, x0 : x0 + CROP]
            ph, pw = patch.shape[:2]
            if ph != CROP or pw != CROP:
                pad = np.zeros((CROP, CROP, 3), np.uint8)
                pad[:ph, :pw] = patch
                patch = pad
            t = torch.from_numpy(np.ascontiguousarray(patch)).to(device)
            t = t.permute(2, 0, 1).float().unsqueeze(0)  # BGR, 0-255, BCHW
            data = model.data_preprocessor({"inputs": t}, training=False)
            with torch.no_grad():
                logits = model(**data, mode="tensor")
                if logits.shape[-2:] != (CROP, CROP):
                    logits = F.interpolate(
                        logits, size=(CROP, CROP), mode="bilinear", align_corners=False
                    )
            logits = logits.float()[0, :, :ph, :pw]
            acc[:, y0 : y0 + ph, x0 : x0 + pw] += logits
            cnt[:, y0 : y0 + ph, x0 : x0 + pw] += 1.0
    return acc / cnt.clamp(min=1.0)


def empty_state():
    return {
        "per_scene": {
            f"Moon_{s}": {"hist": np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64),
                          "n_images": 0, "unmapped_gt_pixels": 0}
            for s in SCENES
        },
        "n_pred": 0,
        "n_scored": 0,
        "infer_sec": 0.0,
    }


def to_json(state):
    return {
        "n_pred": state["n_pred"],
        "n_scored": state["n_scored"],
        "infer_sec": state["infer_sec"],
        "per_scene": {
            scene: {
                "hist": slot["hist"].tolist(),
                "n_images": int(slot["n_images"]),
                "unmapped_gt_pixels": int(slot["unmapped_gt_pixels"]),
            }
            for scene, slot in state["per_scene"].items()
        },
    }


def list_items(data: Path, limit: int = 0):
    items = []
    for s in SCENES:
        images = sorted((data / "test" / f"Moon_{s}" / "color").glob("*.png"))
        if limit:
            images = images[:limit]
        items.append((f"Moon_{s}", images))
    return items


# ------------------------------------------------------------------ worker
def worker(rank, scene_items, args_dict, out_path):
    from mmseg.apis import init_model

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    model = init_model(args_dict["config"], checkpoint=args_dict["checkpoint"], device=device)
    model.eval()
    state = empty_state()
    t0 = time.time()
    total = sum(len(v) for _, v in scene_items)
    seen = 0
    for scene, images in scene_items:
        gt_dir = Path(args_dict["data_root"]) / "test" / scene / "label"
        for ip in images:
            pred = sliding_window_logits(model, cv2.imread(str(ip)), device)
            pred = pred.argmax(0).cpu().numpy().astype(np.uint8)
            state["n_pred"] += 1
            gp = gt_dir / ip.name
            if not gp.exists():
                raise FileNotFoundError(gp)
            gt = load_gt_official(gp)
            if pred.shape != gt.shape:
                raise RuntimeError(f"shape mismatch {ip.name}")
            valid = gt < NUM_CLASSES
            slot = state["per_scene"][scene]
            slot["unmapped_gt_pixels"] += int((~valid).sum())
            np.add.at(slot["hist"], (gt[valid].astype(np.int64), pred[valid].astype(np.int64)), 1)
            slot["n_images"] += 1
            state["n_scored"] += 1
            seen += 1
            if seen % 20 == 0 or seen == total:
                state["infer_sec"] = time.time() - t0
                Path(out_path).write_text(json.dumps(to_json(state), ensure_ascii=False),
                                          encoding="utf-8")
                eta = state["infer_sec"] / seen * (total - seen)
                print(f"[gpu{rank}] {seen}/{total} elapsed={state['infer_sec']:.0f}s "
                      f"eta={eta:.0f}s", flush=True)
    state["infer_sec"] = time.time() - t0
    Path(out_path).write_text(json.dumps(to_json(state), ensure_ascii=False), encoding="utf-8")
    print({"phase": "worker_done", "rank": rank, "n_pred": state["n_pred"]}, flush=True)


def merge(states):
    out = empty_state()
    for st in states:
        out["n_pred"] += st["n_pred"]
        out["n_scored"] += st["n_scored"]
        out["infer_sec"] = max(out["infer_sec"], st["infer_sec"])
        for scene in out["per_scene"]:
            a = out["per_scene"][scene]
            b = st["per_scene"][scene]
            a["hist"] += b["hist"]
            a["n_images"] += b["n_images"]
            a["unmapped_gt_pixels"] += b["unmapped_gt_pixels"]
    return out


def iou_per_class(hist):
    ious = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        tp = hist[c, c]
        denom = hist[c, :].sum() + hist[:, c].sum() - tp
        if denom > 0:
            ious[c] = tp / denom
    return ious


def scene_metrics(hist, n_images, unmapped):
    ious = iou_per_class(hist)
    present = [c for c in range(NUM_CLASSES) if hist[c, :].sum() > 0]
    miou = float(np.mean([ious[c] for c in present])) if present else None
    return {
        "n_images": int(n_images),
        "unmapped_gt_pixels": int(unmapped),
        "present_classes": [EN_NAMES[c] for c in present],
        "mIoU": miou,
        "per_class_IoU": {EN_NAMES[c]: (None if np.isnan(ious[c]) else float(ious[c]))
                          for c in range(NUM_CLASSES)},
        "gt_pixels": {EN_NAMES[c]: int(hist[c, :].sum()) for c in range(NUM_CLASSES)},
    }


def summarize(merged, meta):
    per_scene = {}
    pooled_hist = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    for s in SCENES:
        scene = f"Moon_{s}"
        slot = merged["per_scene"][scene]
        per_scene[scene] = scene_metrics(slot["hist"], slot["n_images"], slot["unmapped_gt_pixels"])
        pooled_hist += slot["hist"]
    pooled = scene_metrics(pooled_hist, sum(v["n_images"] for v in per_scene.values()),
                           sum(v["unmapped_gt_pixels"] for v in per_scene.values()))
    scene_mious = [per_scene[f"Moon_{s}"]["mIoU"] for s in SCENES]
    return {
        "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "role": "stock MMSeg reference row on the paper split; never used for competition submission",
        "split": "train Moon_1/2/4/6/8/9, test Moon_3/5/7",
        "checkpoint": meta["checkpoint"],
        "recipe": "stock MMSeg 1.2.2 SegFormer-B2, crop 512, 20k iter, AdamW lr 6e-5, no val, no ROW/BLV/V_B1C",
        "primary_metric": "pooled mIoU over Moon_3/5/7",
        "pooled_overall_mIoU": pooled["mIoU"],
        "pooled_per_class_IoU": pooled["per_class_IoU"],
        "paper_score_scene_mean_mIoU": float(np.mean(scene_mious)),
        "paper_score_percent": 100.0 * float(np.mean(scene_mious)),
        "per_scene": per_scene,
        "n_images": int(merged["n_scored"]),
        "n_pred": int(merged["n_pred"]),
        "wall_s": round(float(merged["infer_sec"]), 1),
        "gpus": meta["gpus"],
        "inference": {"crop": CROP, "stride": STRIDE, "scales": [1.0]},
        "label_alignment": "official RGB palette -> COLOR_TO_ID (same as training)",
    }


def write_report(path: Path, s: dict):
    def f(x):
        return "—" if x is None or x != x else f"{x:.4f}"

    lines = [
        "# Stock MMSeg 参考基线 · LuSNAR 官方划分（Moon_3/5/7）",
        "",
        f"- 时间（Asia/Shanghai）：{s['created_at']}",
        f"- 权重：`{s['checkpoint']}`",
        "- 配方：MMSeg 1.2.2 原生 SegFormer-B2，crop 512，20k iter，AdamW lr 6e-5，无验证集，"
        "无 ROW/BLV/V_B1C。",
        "- 推理：单尺度滑窗 crop 512 / stride 256（与论文主协议同几何）。",
        "",
        "## 主结果",
        "",
        f"- **pooled mIoU = {100.0 * s['pooled_overall_mIoU']:.2f}%**",
        f"- 三场景平均 mIoU = {s['paper_score_percent']:.2f}%",
        f"- 论文 Table V SegFormer 基线 89.96（不同管线，仅作量级对照）",
        "",
        "| 场景 | 张数 | mIoU | 月壤 | 岩石 | 撞击坑 | 山体 | 天空 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene, v in s["per_scene"].items():
        pc = v["per_class_IoU"]
        lines.append(f"| {scene} | {v['n_images']} | {f(v['mIoU'])} | "
                     + " | ".join(f(pc[k]) for k in EN_NAMES) + " |")
    pc = s["pooled_per_class_IoU"]
    lines.append(f"| **pooled** | {s['n_images']} | **{f(s['pooled_overall_mIoU'])}** | "
                 + " | ".join(f(pc[k]) for k in EN_NAMES) + " |")
    lines += ["", "> AI生成", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",
                    default=str(SR / "work_dirs" / "segformer_b2_stock_20k" / "iter_20000.pth"))
    ap.add_argument("--config", default=str(SR / "configs" / "segformer_b2_lusnar_stock_20k.py"))
    ap.add_argument("--out-dir", default=str(SR / "results"))
    ap.add_argument("--data-root", default=str(PAPER / "data"))
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="per-scene cap for smoke tests")
    args = ap.parse_args()

    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    # custom_imports=['lusnar_stock_dataset'] in the config needs this dir on sys.path
    sys.path.insert(0, str(SR))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_items = list_items(Path(args.data_root), args.limit)
    n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_gpu = max(1, min(args.gpus, n_avail, 2)) if n_avail else 1
    total = sum(len(v) for _, v in scene_items)
    print({"phase": "start", "n": total, "gpus": n_gpu}, flush=True)

    args_dict = {
        "data_root": str(Path(args.data_root).resolve()),
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "gpus": n_gpu,
    }
    parts = [str(out_dir / f"_part_rank{r}.json") for r in range(n_gpu)]
    t0 = time.time()
    if n_gpu == 1:
        worker(0, scene_items, args_dict, parts[0])
    else:
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        procs = []
        for r in range(n_gpu):
            chunk = [(s, imgs[r::n_gpu]) for s, imgs in scene_items]
            p = ctx.Process(target=worker, args=(r, chunk, args_dict, parts[r]))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker exit code {p.exitcode}")

    merged = merge([json.loads(Path(p).read_text(encoding="utf-8")) for p in parts])
    summary = summarize(merged, args_dict)
    summary["wall_s"] = round(time.time() - t0, 1)
    stamp = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
    jpath = out_dir / f"stock_split_eval_{stamp}.json"
    jpath.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    rpath = out_dir / f"stock_split_eval_{stamp}.md"
    write_report(rpath, summary)
    for p in parts:
        Path(p).unlink(missing_ok=True)
    print(json.dumps({"json": str(jpath), "report": str(rpath),
                      "pooled_mIoU": summary["pooled_overall_mIoU"],
                      "scene_mean": summary["paper_score_scene_mean_mIoU"],
                      "wall_s": summary["wall_s"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
