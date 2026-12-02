#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Official-split single-scale evaluation for the pre-registered attribution ladder.

Primary protocol only (scale 1.0, crop 512, stride 256) — no C0/I1a TTA. This keeps
the ladder affordable (one inference pass per config) while remaining the same
metric definition as `eval_paper_split.py` (pooled mIoU principal, scene-mean
reported alongside). Existing C0/I1a results stay in `results/paper_split_eval/`.

Frozen config list: official_split_compare/results/preregistration_2026-11-24.md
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
ROOT = Path("/mnt/data/LuSNAR_Seg")
PAPER = ROOT / "official_split_compare"
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import (  # noqa: E402
    NUM_CLASSES,
    build_segformer,
    ensure_mmcv_stub,
    find_pretrain,
    sliding_window_logits,
)
from lusnar_oneshot_opensource import (  # noqa: E402
    EN_NAMES,
    RowHeightAttn,
    imread_bgr,
    load_gt_official,
)

B5_PRETRAIN = ROOT / "pretrained/mit_b5_20220624-658746d9.pth"


def load_model(checkpoint: Path, project: Path, device):
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.40, device)
    pretrain = find_pretrain(project, str(B5_PRETRAIN))
    core = build_segformer(pretrain, "b5").to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    core.load_state_dict(ckpt["model"])
    core.eval()
    row = None
    if ckpt.get("row_attn"):
        row = RowHeightAttn().to(device)
        row.load_state_dict(ckpt["row_attn"])
        row.eval()
    return core, row, ckpt

ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")

TZ = ZoneInfo("Asia/Shanghai")
SCENES = (3, 5, 7)
CROP, STRIDE = 512, 256


def empty_state():
    return {
        "per_scene": {f"Moon_{s}": {"hist": np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64),
                                    "n_images": 0, "unmapped_gt_pixels": 0}
                      for s in SCENES},
        "n_scored": 0,
        "infer_sec": 0.0,
    }


def to_json(state):
    return {
        "n_scored": state["n_scored"],
        "infer_sec": state["infer_sec"],
        "per_scene": {
            scene: {"hist": slot["hist"].tolist(), "n_images": int(slot["n_images"]),
                    "unmapped_gt_pixels": int(slot["unmapped_gt_pixels"])}
            for scene, slot in state["per_scene"].items()
        },
    }


def worker(rank, scene_items, args_dict, out_path):
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    net, row, _ = load_model(Path(args_dict["checkpoint"]), Path(args_dict["project_root"]), device)
    state = empty_state()
    t0 = time.time()
    total = sum(len(v) for _, v in scene_items)
    seen = 0
    for scene, images in scene_items:
        gt_dir = Path(args_dict["data_root"]) / "test" / scene / "label"
        for ip in images:
            logits = sliding_window_logits(net, imread_bgr(ip), device, crop=CROP, stride=STRIDE,
                                           row_attn=row)
            pred = logits.argmax(0).cpu().numpy().astype(np.uint8)
            gt = load_gt_official(gt_dir / ip.name)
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
                print(f"[gpu{rank}] {seen}/{total} elapsed={state['infer_sec']:.0f}s", flush=True)
    state["infer_sec"] = time.time() - t0
    Path(out_path).write_text(json.dumps(to_json(state), ensure_ascii=False), encoding="utf-8")
    print({"phase": "worker_done", "rank": rank, "n": state["n_scored"]}, flush=True)


def merge(states):
    out = empty_state()
    for st in states:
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
        den = hist[c, :].sum() + hist[:, c].sum() - tp
        if den > 0:
            ious[c] = tp / den
    return ious


def scene_metrics(hist, n_images, unmapped):
    ious = iou_per_class(hist)
    present = [c for c in range(NUM_CLASSES) if hist[c, :].sum() > 0]
    return {
        "n_images": int(n_images),
        "unmapped_gt_pixels": int(unmapped),
        "present_classes": [EN_NAMES[c] for c in present],
        "mIoU": float(np.mean([ious[c] for c in present])),
        "per_class_IoU": {EN_NAMES[c]: (None if np.isnan(ious[c]) else float(ious[c]))
                          for c in range(NUM_CLASSES)},
    }


def summarize(merged, meta):
    per_scene = {}
    pooled = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    for s in SCENES:
        scene = f"Moon_{s}"
        slot = merged["per_scene"][scene]
        per_scene[scene] = scene_metrics(slot["hist"], slot["n_images"], slot["unmapped_gt_pixels"])
        pooled += slot["hist"]
    pooled_m = scene_metrics(pooled, merged["n_scored"], 0)
    scene_mean = float(np.mean([v["mIoU"] for v in per_scene.values()]))
    return {
        "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "role": "paper-split official test, pre-registered ladder; never for competition submission",
        "checkpoint": meta["checkpoint"],
        "config_label": meta["label"],
        "split": "train Moon_1/2/4/6/8/9, test Moon_3/5/7",
        "primary_metric": "pooled mIoU over Moon_3/5/7",
        "pooled_overall_mIoU": pooled_m["mIoU"],
        "pooled_per_class_IoU": pooled_m["per_class_IoU"],
        "paper_score_scene_mean_mIoU": scene_mean,
        "paper_score_percent": 100.0 * scene_mean,
        "per_scene": per_scene,
        "n_images": int(merged["n_scored"]),
        "wall_s": round(float(merged["infer_sec"]), 1),
        "gpus": meta["gpus"],
        "inference": {"crop": CROP, "stride": STRIDE, "scales": [1.0]},
        "label_alignment": "official RGB palette -> COLOR_TO_ID",
    }


def write_md(path, s):
    def f(x):
        return "—" if x is None or x != x else f"{x:.4f}"

    lines = [
        f"# 官方划分单尺度评测 · {s['config_label']}",
        "",
        f"- 时间：{s['created_at']}",
        f"- 权重：`{s['checkpoint']}`",
        "- 协议：单尺度滑窗 crop 512 / stride 256（预注册主协议）",
        f"- **pooled mIoU = {100.0 * s['pooled_overall_mIoU']:.2f}%**；"
        f"scene-mean = {s['paper_score_percent']:.2f}%",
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
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", default=str(PAPER / "results" / "ladder"))
    ap.add_argument("--data-root", default=str(PAPER / "data"))
    ap.add_argument("--project-root", default=str(ROOT))
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep-hist", action="store_true", help="save per-scene and pooled confusion matrices")
    args = ap.parse_args()

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for s in SCENES:
        imgs = sorted((Path(args.data_root) / "test" / f"Moon_{s}" / "color").glob("*.png"))
        if args.limit:
            imgs = imgs[:args.limit]
        items.append((f"Moon_{s}", imgs))
    n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_gpu = max(1, min(args.gpus, n_avail, 2)) if n_avail else 1
    label = args.label or Path(args.checkpoint).resolve().parent.name
    a = {"checkpoint": str(Path(args.checkpoint).resolve()),
         "project_root": str(Path(args.project_root).resolve()),
         "data_root": str(Path(args.data_root).resolve()),
         "gpus": n_gpu, "label": label}
    parts = [str(out_dir / f"_part_{label}_r{r}.json") for r in range(n_gpu)]
    print({"phase": "start", "label": label, "n": sum(len(v) for _, v in items),
           "gpus": n_gpu}, flush=True)
    t0 = time.time()
    if n_gpu == 1:
        worker(0, items, a, parts[0])
    else:
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = []
        for r in range(n_gpu):
            chunk = [(s, imgs[r::n_gpu]) for s, imgs in items]
            p = ctx.Process(target=worker, args=(r, chunk, a, parts[r]))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker exit {p.exitcode}")
    merged = merge([json.loads(Path(p).read_text(encoding="utf-8")) for p in parts])
    summary = summarize(merged, a)
    summary["wall_s"] = round(time.time() - t0, 1)
    stamp = datetime.now(TZ).strftime("%Y%m%d_%H%M%S")
    if args.keep_hist:
        hist_path = out_dir / f"official_{label}_{stamp}_hist.npz"
        arrays = {}
        pooled_h = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
        unmapped = {}
        for scene, slot in merged["per_scene"].items():
            h = np.asarray(slot["hist"], np.int64)
            arrays[scene] = h
            pooled_h += h
            unmapped[scene] = int(slot["unmapped_gt_pixels"])
        arrays["pooled"] = pooled_h
        np.savez_compressed(hist_path, **arrays)
        summary["hist_npz"] = str(hist_path)
        summary["unmapped_gt_pixels"] = unmapped
        summary["checkpoint_selection"] = "last iteration only; this eval did not select the checkpoint"
    j = out_dir / f"official_{label}_{stamp}.json"
    j.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    m = out_dir / f"official_{label}_{stamp}.md"
    write_md(m, summary)
    for p in parts:
        Path(p).unlink(missing_ok=True)
    print(json.dumps({"json": str(j), "md": str(m),
                      "pooled_mIoU": summary["pooled_overall_mIoU"],
                      "scene_mean": summary["paper_score_scene_mean_mIoU"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
