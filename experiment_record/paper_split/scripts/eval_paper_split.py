#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paper-split evaluation on Moon_3/5/7 (LuSNAR official split).

Protocol (fixed before the run):
  PRIMARY   single-scale sliding-window inference (scale 1.0, crop 512, stride 256).
  SECONDARY C0 equal TTA (0.75/1.0/1.25 mean logits) and I1a per-class scale
            weights frozen from the competition Scene5 phase. I1a is reported only;
            nothing is selected on the paper test set.

Per-scene mIoU follows the organizer rule: average IoU over the classes that have
GT pixels in that scene. The paper score is the mean of the three scene mIoUs.
Labels are the official RGB labels in data/test/Moon_{3,5,7}/label mapped through
COLOR_TO_ID (the same palette as training).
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
PAPER = SCRIPT.parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import (  # noqa: E402
    NUM_CLASSES,
    ensure_mmcv_stub,
    sliding_window_logits,
)
from lusnar_oneshot_opensource import (  # noqa: E402
    EN_NAMES,
    imread_bgr,
    load_gt_official,
    load_model,
)

ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")

TZ = ZoneInfo("Asia/Shanghai")
SCENES = (3, 5, 7)
SCALES = (0.75, 1.0, 1.25)
CROP, STRIDE = 512, 256
PAPER_BASELINE_MIOU = 89.96  # LuSNAR paper SegFormer baseline (percent)
PROTOCOLS = ("single_scale", "C0_equal_tta", "I1a_best_scale_per_class")
PRIMARY = "single_scale"


def load_i1a_weights(project: Path) -> np.ndarray:
    proto = json.loads(
        (project / "results" / "inference_phase" / "protocols.json").read_text(encoding="utf-8")
    )
    W = np.asarray(proto["candidates"]["I1a_best_scale_per_class"]["weights"], np.float32)
    if W.shape != (NUM_CLASSES, len(SCALES)):
        raise RuntimeError(f"unexpected I1a weights shape {W.shape}")
    return W


def fuse_weighted(logits_list, W: np.ndarray) -> torch.Tensor:
    wt = torch.as_tensor(W, device=logits_list[0].device, dtype=logits_list[0].dtype)
    out = torch.zeros_like(logits_list[0])
    for c in range(logits_list[0].shape[0]):
        for si, z in enumerate(logits_list):
            out[c] += wt[c, si] * z[c]
    return out


@torch.no_grad()
def predict_all(net, img_bgr, device, row, W_i1a) -> dict:
    h0, w0 = img_bgr.shape[:2]
    scale_logits = []
    acc = torch.zeros(NUM_CLASSES, h0, w0, device=device, dtype=torch.float32)
    for scale in SCALES:
        nh = max(1, int(round(h0 * scale)))
        nw = max(1, int(round(w0 * scale)))
        img_s = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        logits = sliding_window_logits(
            net, img_s, device, crop=CROP, stride=STRIDE, row_attn=row
        )
        logits = F.interpolate(
            logits.unsqueeze(0), size=(h0, w0), mode="bilinear", align_corners=False
        )[0]
        scale_logits.append(logits)
        acc += logits
    return {
        "single_scale": scale_logits[SCALES.index(1.0)].argmax(0).cpu().numpy().astype(np.uint8),
        "C0_equal_tta": acc.argmax(0).cpu().numpy().astype(np.uint8),
        "I1a_best_scale_per_class": fuse_weighted(scale_logits, W_i1a)
        .argmax(0)
        .cpu()
        .numpy()
        .astype(np.uint8),
    }


def empty_state():
    return {
        "per_scene": {
            f"Moon_{s}": {
                name: {"hist": np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64), "n_images": 0,
                       "unmapped_gt_pixels": 0}
                for name in PROTOCOLS
            }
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
                name: {
                    "hist": slot["hist"].tolist(),
                    "n_images": int(slot["n_images"]),
                    "unmapped_gt_pixels": int(slot["unmapped_gt_pixels"]),
                }
                for name, slot in protos.items()
            }
            for scene, protos in state["per_scene"].items()
        },
    }


def from_json(payload):
    state = empty_state()
    state["n_pred"] = int(payload.get("n_pred") or 0)
    state["n_scored"] = int(payload.get("n_scored") or 0)
    state["infer_sec"] = float(payload.get("infer_sec") or 0.0)
    for scene, protos in (payload.get("per_scene") or {}).items():
        for name, slot in protos.items():
            dst = state["per_scene"][scene][name]
            dst["hist"] = np.asarray(slot["hist"], np.int64)
            dst["n_images"] = int(slot["n_images"])
            dst["unmapped_gt_pixels"] = int(slot["unmapped_gt_pixels"])
    return state


def list_items(data: Path, limit: int = 0):
    items = []
    for s in SCENES:
        color_dir = data / "test" / f"Moon_{s}" / "color"
        images = sorted(color_dir.glob("*.png"))
        if limit:
            images = images[:limit]
        items.append((f"Moon_{s}", images))
    return items


def worker(rank, scene_items, args_dict, out_path):
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    net, row, _ = load_model(Path(args_dict["checkpoint"]), Path(args_dict["project_root"]), device)
    W = np.asarray(args_dict["W_i1a"], np.float32)
    state = empty_state()
    t0 = time.time()
    total = sum(len(v) for _, v in scene_items)
    seen = 0
    for scene, images in scene_items:
        gt_dir = Path(args_dict["data_root"]) / "test" / scene / "label"
        for ip in images:
            preds = predict_all(net, imread_bgr(ip), device, row, W)
            state["n_pred"] += 1
            gp = gt_dir / ip.name
            if not gp.exists():
                raise FileNotFoundError(gp)
            gt = load_gt_official(gp)
            valid = gt < NUM_CLASSES
            g = gt[valid].astype(np.int64)
            for name, pred in preds.items():
                if pred.shape != gt.shape:
                    raise RuntimeError(f"shape mismatch {ip.name}")
                slot = state["per_scene"][scene][name]
                slot["unmapped_gt_pixels"] += int((~valid).sum())
                np.add.at(slot["hist"], (g, pred[valid].astype(np.int64)), 1)
                slot["n_images"] += 1
            state["n_scored"] += 1
            seen += 1
            if seen % 20 == 0 or seen == total:
                state["infer_sec"] = time.time() - t0
                Path(out_path).write_text(json.dumps(to_json(state), ensure_ascii=False), encoding="utf-8")
                eta = state["infer_sec"] / seen * (total - seen)
                print(f"[gpu{rank}] {seen}/{total} elapsed={state['infer_sec']:.0f}s eta={eta:.0f}s", flush=True)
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
            for name in PROTOCOLS:
                a = out["per_scene"][scene][name]
                b = st["per_scene"][scene][name]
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
    protos = {}
    for name in PROTOCOLS:
        per_scene = {}
        pooled_hist = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
        for s in SCENES:
            scene = f"Moon_{s}"
            slot = merged["per_scene"][scene][name]
            per_scene[scene] = scene_metrics(slot["hist"], slot["n_images"], slot["unmapped_gt_pixels"])
            pooled_hist += slot["hist"]
        scene_mious = [per_scene[f"Moon_{s}"]["mIoU"] for s in SCENES]
        proto_miou = float(np.mean(scene_mious))
        pooled = scene_metrics(pooled_hist, sum(v["n_images"] for v in per_scene.values()),
                               per_scene[f"Moon_{SCENES[0]}"]["unmapped_gt_pixels"])
        protos[name] = {
            "per_scene": per_scene,
            "paper_score_scene_mean_mIoU": proto_miou,
            "paper_score_percent": 100.0 * proto_miou,
            "delta_vs_paper_baseline_pt": 100.0 * proto_miou - PAPER_BASELINE_MIOU,
            "pooled_overall_mIoU": pooled["mIoU"],
            "pooled_per_class_IoU": pooled["per_class_IoU"],
        }
    return {
        "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "role": "paper-split test result (LuSNAR official split); never used for competition submission or recipe selection",
        "split": "train Moon_1/2/4/6/8/9, test Moon_3/5/7",
        "checkpoint": meta["checkpoint"],
        "ckpt_iter": meta.get("ckpt_iter"),
        "primary_protocol": PRIMARY,
        "primary_paper_score_percent": protos[PRIMARY]["paper_score_percent"],
        "paper_baseline_mIoU_percent": PAPER_BASELINE_MIOU,
        "protocols": protos,
        "n_images": int(merged["n_scored"]),
        "n_pred": int(merged["n_pred"]),
        "wall_s": round(float(merged["infer_sec"]), 1),
        "gpus": meta["gpus"],
        "inference": {"crop": CROP, "stride": STRIDE, "scales": list(SCALES), "row_attn": True},
        "label_alignment": "official RGB palette -> COLOR_TO_ID (same as training)",
    }


def fmt(x, nd=4):
    if x is None:
        return "—"
    try:
        x = float(x)
        return "—" if x != x else f"{x:.{nd}f}"
    except Exception:
        return str(x)


def write_report(path: Path, s: dict):
    p = s["protocols"][PRIMARY]
    lines = [
        "# 论文口径评测 · LuSNAR 官方划分（Moon_3/5/7）",
        "",
        f"- 时间（Asia/Shanghai）：{s['created_at']}",
        f"- 权重：`{s['checkpoint']}`（iter {s.get('ckpt_iter')}）",
        "- 划分：训练 Moon_1/2/4/6/8/9（8551 对），测试 Moon_3/5/7（4458 张）。",
        "- 模型/训练：SegFormer-B2 + V_B1C + ROW + BLV，crop 512，20k iter，batch 48/卡，lr 6e-5，bf16，seed 42，无验证集。",
        "- 推理：滑窗 crop 512 / stride 256；主指标为单尺度（scale 1.0）。",
        "",
        "## 主结果（单尺度）",
        "",
        f"| 场景 | 张数 | mIoU | 参与计分类别 |",
        "|---|---:|---:|---|",
    ]
    for scene, v in p["per_scene"].items():
        lines.append(f"| {scene} | {v['n_images']} | {fmt(v['mIoU'])} | {', '.join(v['present_classes'])} |")
    lines += [
        f"| **三场景平均** | {s['n_images']} | **{fmt(p['paper_score_scene_mean_mIoU'])}** | |",
        "",
        f"- 百分制：**{p['paper_score_percent']:.2f}**",
        f"- 论文 SegFormer 基线：{PAPER_BASELINE_MIOU:.2f}",
        f"- 差值：**{p['delta_vs_paper_baseline_pt']:+.2f} pt**",
        "",
        "## 次要协议（不用于选模）",
        "",
        "| 协议 | Moon_3 | Moon_5 | Moon_7 | 三场景平均 | 百分制 | vs 89.96 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in PROTOCOLS:
        q = s["protocols"][name]
        m = {k: v["mIoU"] for k, v in q["per_scene"].items()}
        lines.append(
            f"| {name}{'（主）' if name == PRIMARY else ''} | {fmt(m['Moon_3'])} | {fmt(m['Moon_5'])} | "
            f"{fmt(m['Moon_7'])} | {fmt(q['paper_score_scene_mean_mIoU'])} | "
            f"{q['paper_score_percent']:.2f} | {q['delta_vs_paper_baseline_pt']:+.2f} |"
        )
    lines += [
        "",
        "> C0 为等权多尺度；I1a 的逐类尺度权重冻结自比赛 Scene5 阶段（Moon_5 在本划分中是测试场景），",
        "> 因此 I1a 只作参考，论文主结果以单尺度为准。",
        "",
        "## 逐类 IoU（单尺度，按场景）",
        "",
        "| 场景 | 月壤 | 岩石 | 撞击坑 | 山体 | 天空 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scene, v in p["per_scene"].items():
        pc = v["per_class_IoU"]
        lines.append(f"| {scene} | " + " | ".join(fmt(pc[k]) for k in EN_NAMES) + " |")
    lines += [
        "",
        "## 说明",
        "",
        "- 场景 mIoU 只对「该场景 GT 中确实出现」的类别取平均（主办方口径）。",
        "- 测试标签只在本脚本评分时读取，未参与训练、选模或超参调整。",
        "- 本轮结果不用于比赛提交，比赛提交包保持 2026-11-18 的 I1a 版本不变。",
        "",
        "> AI生成",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(PAPER / "work_dirs" / "train_ROW_BLV_20k_paper_split" / "last.pth"))
    ap.add_argument("--out-dir", default=str(PAPER / "results" / "paper_split_eval"))
    ap.add_argument("--data-root", default=str(PAPER / "data"))
    ap.add_argument("--project-root", default=str(ROOT))
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="per-scene cap for smoke tests")
    args = ap.parse_args()

    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    W = load_i1a_weights(Path(args.project_root))
    scene_items = list_items(Path(args.data_root), args.limit)
    n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_gpu = max(1, min(args.gpus, n_avail, 2)) if n_avail else 1
    print({"phase": "start", "n": sum(len(v) for _, v in scene_items), "gpus": n_gpu,
           "W_i1a": W.tolist()}, flush=True)

    args_dict = {
        "project_root": str(Path(args.project_root).resolve()),
        "data_root": str(Path(args.data_root).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "W_i1a": W.tolist(),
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
            pr = ctx.Process(target=worker, args=(r, chunk, args_dict, parts[r]))
            pr.start()
            procs.append(pr)
        for pr in procs:
            pr.join()
            if pr.exitcode != 0:
                raise RuntimeError(f"worker failed exit={pr.exitcode}")
    wall = time.time() - t0
    merged = merge([from_json(json.loads(Path(p).read_text(encoding="utf-8"))) for p in parts])
    merged["infer_sec"] = wall
    ckpt = torch.load(args_dict["checkpoint"], map_location="cpu", weights_only=False)
    summary = summarize(merged, {"checkpoint": args_dict["checkpoint"], "ckpt_iter": ckpt.get("iter"),
                                 "gpus": n_gpu})
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir / "paper_report.md", summary)
    print({"phase": "done", "primary_mIoU": summary["protocols"][PRIMARY]["paper_score_scene_mean_mIoU"],
           "primary_percent": summary["protocols"][PRIMARY]["paper_score_percent"],
           "delta_pt": summary["protocols"][PRIMARY]["delta_vs_paper_baseline_pt"]}, flush=True)


if __name__ == "__main__":
    main()
