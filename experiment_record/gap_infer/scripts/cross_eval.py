#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Swap inference protocols between the stock MMSeg weight and portable S_BASE.

Does not train, does not pick a checkpoint, and does not write into old result
files. Moon_3/5/7 were already used in historical method search.

One process evaluates one weight family and every requested protocol, so the
protocol delta is not mixed with a second load of the weights.

Protocols
  stock_slide_fp32
      Native 1024, crop 512 / stride 256. BGR uint8 goes through the MMSeg
      data preprocessor (BGR to RGB, ImageNet norm). fp32. This is the
      protocol that produced pooled mIoU 0.897279.
  portable_slide_bf16
      Same window geometry. ImageNet RGB mean/std are applied to BGR with no
      channel swap, under bf16 autocast. This is the protocol that produced
      pooled mIoU 0.934504 for S_BASE seed 42.
  stock_whole_native / portable_whole_native
      One forward at 1024. This config's SegDataPreProcessor applies size
      (512, 512) only while training, so MMSeg test mode "whole" does not
      resize. Logits are bilinearly upsampled to 1024, align_corners=False.
  stock_whole_resize512 / portable_whole_resize512
      cv2 resize the image to 512, one forward, bilinear upsample to 1024.
      This is the "scale to 512 then whole-image" hypothesis. It is not what
      the reported 0.897279 run did.

Run stock family with the lusnar_stock interpreter and portable family with
the lusnar interpreter. Those are the interpreters that produced the two
reference scores.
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
GAP = SCRIPT.parents[1]
PAPER = GAP.parent
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from _lusnar_common import COLOR_TO_ID, MEAN, NUM_CLASSES, STD, _preprocess_bgr  # noqa: E402

EN_NAMES = ["regolith", "rock", "crater", "mountain", "sky"]
SCENES = (3, 5, 7)
CROP, STRIDE = 512, 256
TZ = ZoneInfo("Asia/Shanghai")

STOCK_CFG = PAPER / "stock_repro" / "configs" / "segformer_b2_lusnar_stock_20k.py"
STOCK_CKPT = PAPER / "stock_repro" / "work_dirs" / "segformer_b2_stock_20k" / "iter_20000.pth"
PORT_CKPT = (
    PAPER / "core_clean" / "work_dirs" / "train_S_BASE_20k_core_s42_b24" / "last.pth"
)

FAMILY_PROTOCOLS = {
    "stock": [
        "stock_slide_fp32",
        "bgr_slide_fp32",
        "stock_whole_native",
        "stock_whole_resize512",
    ],
    "portable": [
        "portable_slide_bf16",
        "bgr_slide_fp32",
        "stock_slide_fp32",
        "portable_whole_native",
        "portable_whole_resize512",
    ],
}


def load_gt(path: Path) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    out = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    for color, cid in COLOR_TO_ID.items():
        out[np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)] = cid
    return out


def read_bgr(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def window_origins(length: int, crop: int = CROP, stride: int = STRIDE):
    starts = list(range(0, max(length - crop, 0) + 1, stride)) or [0]
    last = max(0, length - crop)
    if starts[-1] != last:
        starts.append(last)
    return starts


def take_patch(img: np.ndarray, y0: int, x0: int):
    patch = img[y0 : y0 + CROP, x0 : x0 + CROP]
    ph, pw = patch.shape[:2]
    if ph != CROP or pw != CROP:
        pad = np.zeros((CROP, CROP, 3), np.uint8)
        pad[:ph, :pw] = patch
        patch = pad
    return patch, ph, pw


def preprocess_rgb_from_bgr(patch: np.ndarray) -> torch.Tensor:
    rgb = np.ascontiguousarray(patch[:, :, ::-1])
    img_f = (rgb.astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1))).float()


def empty_slots(protocols):
    return {
        name: {
            "hist": np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64),
            "n_images": 0,
            "unmapped_gt_pixels": 0,
        }
        for name in protocols
    }


def empty_records(protocols):
    return {name: {"scene": [], "name": [], "hist": []} for name in protocols}


def add_pred(slot, record, scene_id, name, gt, pred):
    if pred.shape != gt.shape:
        raise RuntimeError(f"shape mismatch {name}: pred {pred.shape} gt {gt.shape}")
    valid = gt < NUM_CLASSES
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int32)
    np.add.at(hist, (g, p), 1)
    slot["hist"] += hist
    slot["unmapped_gt_pixels"] += int((~valid).sum())
    slot["n_images"] += 1
    record["scene"].append(int(scene_id))
    record["name"].append(name)
    record["hist"].append(hist)


def slots_to_json(slots, n_scored, infer_sec):
    return {
        "n_scored": int(n_scored),
        "infer_sec": float(infer_sec),
        "per_scene_hist_sum_note": "worker hist is this rank only",
        "protocols": {
            name: {
                "hist": slot["hist"].tolist(),
                "n_images": int(slot["n_images"]),
                "unmapped_gt_pixels": int(slot["unmapped_gt_pixels"]),
            }
            for name, slot in slots.items()
        },
    }


def save_records(path: Path, records):
    payload = {}
    for name, rec in records.items():
        payload[f"{name}__scene"] = np.asarray(rec["scene"], dtype=np.int16)
        payload[f"{name}__name"] = np.asarray(rec["name"], dtype="U64")
        if rec["hist"]:
            payload[f"{name}__hist"] = np.stack(rec["hist"]).astype(np.int32)
        else:
            payload[f"{name}__hist"] = np.zeros((0, NUM_CLASSES, NUM_CLASSES), np.int32)
    np.savez_compressed(path, **payload)


def logits_to_label(logits: torch.Tensor) -> np.ndarray:
    if logits.dim() == 4:
        logits = logits[0]
    return logits.argmax(0).to(dtype=torch.uint8).cpu().numpy()


def upsample(logits: torch.Tensor, size):
    if logits.dim() == 3:
        logits = logits.unsqueeze(0)
    if tuple(logits.shape[-2:]) != tuple(size):
        logits = F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)
    return logits


def stock_slide(model, img, device, bgr_norm: bool) -> np.ndarray:
    """fp32 slide. bgr_norm applies the portable mean/std with no channel swap.

    bf16 autocast is not used here. Torch 2.0.1 in lusnar_stock has no
    bilinear upsample kernel for bfloat16, and SegformerHead resizes inside
    the forward. The dtype contrast is measured on the portable weight.
    """
    h, w = img.shape[:2]
    acc = torch.zeros(NUM_CLASSES, h, w, device=device, dtype=torch.float32)
    cnt = torch.zeros(1, h, w, device=device, dtype=torch.float32)
    for y0 in window_origins(h):
        for x0 in window_origins(w):
            patch, ph, pw = take_patch(img, y0, x0)
            if bgr_norm:
                t = _preprocess_bgr(patch).unsqueeze(0).to(device)
                logits = model(inputs=t, mode="tensor")
            else:
                t = torch.from_numpy(np.ascontiguousarray(patch)).to(device)
                t = t.permute(2, 0, 1).float().unsqueeze(0)
                data = model.data_preprocessor({"inputs": t}, training=False)
                logits = model(**data, mode="tensor")
            logits = upsample(logits, (CROP, CROP))
            logits = logits.float()[0, :, :ph, :pw]
            acc[:, y0 : y0 + ph, x0 : x0 + pw] += logits
            cnt[:, y0 : y0 + ph, x0 : x0 + pw] += 1.0
    return logits_to_label(acc / cnt.clamp(min=1.0))


def stock_whole(model, img, device, resize512: bool) -> np.ndarray:
    h, w = img.shape[:2]
    view = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR) if resize512 else img
    t = torch.from_numpy(np.ascontiguousarray(view)).to(device)
    t = t.permute(2, 0, 1).float().unsqueeze(0)
    data = model.data_preprocessor({"inputs": t}, training=False)
    logits = model(**data, mode="tensor")
    logits = upsample(logits, (h, w))
    return logits_to_label(logits)


def portable_slide_native(net, img, device) -> np.ndarray:
    from _lusnar_common import sliding_window_logits

    logits = sliding_window_logits(net, img, device, crop=CROP, stride=STRIDE, row_attn=None)
    return logits_to_label(logits)


def portable_slide_bgr_fp32(net, img, device) -> np.ndarray:
    """Portable channel order, fp32. Same geometry as the bf16 native slide."""
    from _lusnar_common import _forward_logits

    h, w = img.shape[:2]
    acc = torch.zeros(NUM_CLASSES, h, w, device=device, dtype=torch.float32)
    cnt = torch.zeros(1, h, w, device=device, dtype=torch.float32)
    for y0 in window_origins(h):
        for x0 in window_origins(w):
            patch, ph, pw = take_patch(img, y0, x0)
            t = _preprocess_bgr(patch).unsqueeze(0).to(device)
            logits = _forward_logits(net, t)
            logits = upsample(logits, (CROP, CROP))
            logits = logits.float()[0, :, :ph, :pw]
            acc[:, y0 : y0 + ph, x0 : x0 + pw] += logits
            cnt[:, y0 : y0 + ph, x0 : x0 + pw] += 1.0
    return logits_to_label(acc / cnt.clamp(min=1.0))


def portable_slide_stock_pp(net, img, device) -> np.ndarray:
    from _lusnar_common import _forward_logits

    h, w = img.shape[:2]
    acc = torch.zeros(NUM_CLASSES, h, w, device=device, dtype=torch.float32)
    cnt = torch.zeros(1, h, w, device=device, dtype=torch.float32)
    for y0 in window_origins(h):
        for x0 in window_origins(w):
            patch, ph, pw = take_patch(img, y0, x0)
            t = preprocess_rgb_from_bgr(patch).unsqueeze(0).to(device)
            logits = _forward_logits(net, t)
            logits = upsample(logits, (CROP, CROP))
            logits = logits.float()[0, :, :ph, :pw]
            acc[:, y0 : y0 + ph, x0 : x0 + pw] += logits
            cnt[:, y0 : y0 + ph, x0 : x0 + pw] += 1.0
    return logits_to_label(acc / cnt.clamp(min=1.0))


def portable_whole(net, img, device, resize512: bool) -> np.ndarray:
    from _lusnar_common import _forward_logits

    h, w = img.shape[:2]
    view = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR) if resize512 else img
    t = _preprocess_bgr(view).unsqueeze(0).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        logits = _forward_logits(net, t)
    logits = upsample(logits, (h, w))
    return logits_to_label(logits)


def list_items(data_root: Path, limit: int):
    items = []
    for scene in SCENES:
        images = sorted((data_root / "test" / f"Moon_{scene}" / "color").glob("*.png"))
        if limit:
            images = images[:limit]
        items.append((scene, images))
    return items


def predict_all(family, model, img, device, protocols):
    out = {}
    for name in protocols:
        if family == "stock" and name == "stock_slide_fp32":
            out[name] = stock_slide(model, img, device, bgr_norm=False)
        elif family == "stock" and name == "bgr_slide_fp32":
            out[name] = stock_slide(model, img, device, bgr_norm=True)
        elif family == "stock" and name == "stock_whole_native":
            out[name] = stock_whole(model, img, device, resize512=False)
        elif family == "stock" and name == "stock_whole_resize512":
            out[name] = stock_whole(model, img, device, resize512=True)
        elif family == "portable" and name == "portable_slide_bf16":
            out[name] = portable_slide_native(model, img, device)
        elif family == "portable" and name == "bgr_slide_fp32":
            out[name] = portable_slide_bgr_fp32(model, img, device)
        elif family == "portable" and name == "stock_slide_fp32":
            out[name] = portable_slide_stock_pp(model, img, device)
        elif family == "portable" and name == "portable_whole_native":
            out[name] = portable_whole(model, img, device, resize512=False)
        elif family == "portable" and name == "portable_whole_resize512":
            out[name] = portable_whole(model, img, device, resize512=True)
        else:
            raise RuntimeError(f"unknown protocol {family} {name}")
    return out


def load_stock(device, config, checkpoint):
    sys.path.insert(0, str(PAPER / "stock_repro"))
    from mmseg.apis import init_model

    model = init_model(str(config), checkpoint=str(checkpoint), device=str(device))
    model.eval()
    return model


def load_portable(device, checkpoint):
    from _lusnar_common import build_segformer_b2, ensure_mmcv_stub, find_pretrain

    ensure_mmcv_stub(ROOT / "tools" / "portable" / "_lusnar_common.py")
    core = build_segformer_b2(find_pretrain(ROOT)).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if ckpt.get("recipe") not in (None, "S_BASE"):
        raise RuntimeError(f"refusing non-S_BASE checkpoint recipe={ckpt.get('recipe')}")
    if ckpt.get("row_attn"):
        raise RuntimeError("refusing a checkpoint that carries row_attn weights")
    core.load_state_dict(ckpt["model"])
    core.eval()
    return core


def worker(rank, scene_items, args_dict, out_json, out_npz):
    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    cv2.setNumThreads(1)
    torch.set_grad_enabled(False)
    import logging
    logging.getLogger("mmengine").setLevel(logging.ERROR)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    family = args_dict["family"]
    protocols = args_dict["protocols"]
    if family == "stock":
        model = load_stock(device, args_dict["config"], args_dict["checkpoint"])
    else:
        model = load_portable(device, args_dict["checkpoint"])
    slots = empty_slots(protocols)
    records = empty_records(protocols)
    total = sum(len(v) for _, v in scene_items)
    seen = 0
    t0 = time.time()
    for scene, images in scene_items:
        gt_dir = Path(args_dict["data_root"]) / "test" / f"Moon_{scene}" / "label"
        for ip in images:
            img = read_bgr(ip)
            gt = load_gt(gt_dir / ip.name)
            preds = predict_all(family, model, img, device, protocols)
            for name, pred in preds.items():
                add_pred(slots[name], records[name], scene, ip.name, gt, pred)
            seen += 1
            if seen % 50 == 0 or seen == total:
                elapsed = time.time() - t0
                Path(out_json).write_text(
                    json.dumps(slots_to_json(slots, seen, elapsed), ensure_ascii=False),
                    encoding="utf-8",
                )
                eta = elapsed / seen * (total - seen)
                print(
                    f"PROGRESS family={family} gpu={rank} {seen}/{total} "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s",
                    flush=True,
                )
    elapsed = time.time() - t0
    Path(out_json).write_text(
        json.dumps(slots_to_json(slots, seen, elapsed), ensure_ascii=False),
        encoding="utf-8",
    )
    save_records(Path(out_npz), records)
    print({"phase": "worker_done", "rank": rank, "n": seen, "family": family}, flush=True)


def iou_per_class(hist):
    ious = np.full(NUM_CLASSES, np.nan)
    for c in range(NUM_CLASSES):
        tp = hist[c, c]
        denom = hist[c, :].sum() + hist[:, c].sum() - tp
        if denom > 0:
            ious[c] = tp / denom
    return ious


def scene_metrics(hist):
    ious = iou_per_class(hist)
    present = [c for c in range(NUM_CLASSES) if hist[c, :].sum() > 0]
    miou = float(np.mean([ious[c] for c in present])) if present else None
    return {
        "present_classes": [EN_NAMES[c] for c in present],
        "mIoU": miou,
        "per_class_IoU": {
            EN_NAMES[c]: (None if np.isnan(ious[c]) else float(ious[c]))
            for c in range(NUM_CLASSES)
        },
        "gt_pixels": {EN_NAMES[c]: int(hist[c, :].sum()) for c in range(NUM_CLASSES)},
    }


def metrics_from_merged(path: Path):
    """Sum a merged per-image npz. hist rows are GT, columns are prediction."""
    data = np.load(path, allow_pickle=False)
    scenes = data["scene"]
    hist = data["hist"]
    acc = {scene: np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64) for scene in SCENES}
    counts = {scene: 0 for scene in SCENES}
    for i, scene in enumerate(scenes.tolist()):
        acc[int(scene)] += hist[i].astype(np.int64)
        counts[int(scene)] += 1
    return acc, counts


def protocol_doc(family, name):
    docs = {
        "stock_slide_fp32": "native slide 512/256, BGR to RGB ImageNet norm, fp32",
        "bgr_slide_fp32": "native slide 512/256, RGB mean/std applied to BGR, fp32",
        "portable_slide_bf16": "native slide 512/256, RGB mean/std on BGR, bf16",
        "stock_whole_native": "one forward at 1024, stock preprocessor, fp32, bilinear to 1024",
        "portable_whole_native": "one forward at 1024, portable BGR norm, bf16, bilinear to 1024",
        "stock_whole_resize512": "cv2 resize to 512, stock preprocessor, fp32, bilinear to 1024",
        "portable_whole_resize512": "cv2 resize to 512, portable BGR norm, bf16, bilinear to 1024",
    }
    return {
        "family": family,
        "protocol": name,
        "description": docs[name],
        "checkpoint_selection": "not used; last or iter_20000 only",
        "test_set_already_seen": True,
    }


def write_protocol_outputs(out_dir: Path, family, checkpoint, protocols, wall_s, gpus, tag_prefix):
    # Unmapped pixels are excluded before the 5x5 hist is stored. Previous full
    # evals of this split recorded zero unmapped GT pixels.
    written = []
    for name in protocols:
        tag = f"{tag_prefix}{family}_weights__{name}"
        acc, counts = metrics_from_merged(out_dir / f"{tag}_per_image.npz")
        per_scene = {}
        pooled = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
        for scene in SCENES:
            hist = acc[scene]
            pooled += hist
            row = scene_metrics(hist)
            row["n_images"] = int(counts[scene])
            per_scene[f"Moon_{scene}"] = row
        pooled_m = scene_metrics(pooled)
        scene_mious = [per_scene[f"Moon_{s}"]["mIoU"] for s in SCENES]
        summary = {
            "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"),
            "timezone": "Asia/Shanghai",
            "role": "inference-protocol attribution only; not a training result",
            "tag": tag,
            "split": "test Moon_3/5/7; train scenes were not re-scored",
            "checkpoint": str(checkpoint),
            "weights_family": family,
            **protocol_doc(family, name),
            "primary_metric": "pooled mIoU over Moon_3/5/7",
            "pooled_overall_mIoU": pooled_m["mIoU"],
            "pooled_per_class_IoU": pooled_m["per_class_IoU"],
            "pooled_gt_pixels": pooled_m["gt_pixels"],
            "scene_mean_mIoU": float(np.mean(scene_mious)),
            "per_scene": per_scene,
            "n_images": int(sum(counts.values())),
            "wall_s": wall_s,
            "wall_s_is_combined_pass": True,
            "gpus": gpus,
            "hist_definition": "hist[gt, pred]",
            "disclosure": (
                "Moon_3/5/7 were already viewed in historical TTA, I1a and SIR. "
                "This pass does not choose a checkpoint, seed, or module."
            ),
        }
        jpath = out_dir / f"{tag}.json"
        jpath.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"SCORE {tag} pooled={summary['pooled_overall_mIoU']:.10f} "
            f"scene_mean={summary['scene_mean_mIoU']:.10f} n={summary['n_images']}",
            flush=True,
        )
        written.append(summary)
    return written


def merge_per_image(out_dir: Path, family, protocols, part_npzs, tag_prefix):
    merged = {}
    for name in protocols:
        scenes = []
        names = []
        hists = []
        for path in part_npzs:
            data = np.load(path, allow_pickle=False)
            scenes.append(data[f"{name}__scene"])
            names.append(data[f"{name}__name"])
            hists.append(data[f"{name}__hist"])
        scene = np.concatenate(scenes)
        name_arr = np.concatenate(names)
        hist = np.concatenate(hists)
        order = np.asarray(
            sorted(range(len(scene)), key=lambda i: (int(scene[i]), str(name_arr[i])))
        )
        scene, name_arr, hist = scene[order], name_arr[order], hist[order]
        pairs = list(zip(scene.tolist(), name_arr.tolist()))
        if len(pairs) != len(set(pairs)):
            raise RuntimeError(f"duplicate image in {name}")
        tag = f"{tag_prefix}{family}_weights__{name}"
        dest = out_dir / f"{tag}_per_image.npz"
        np.savez_compressed(dest, scene=scene, name=name_arr, hist=hist)
        merged[name] = dest
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("stock", "portable"), required=True)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--config", default=str(STOCK_CFG))
    ap.add_argument("--data-root", default=str(PAPER / "data"))
    ap.add_argument("--out-dir", default=str(GAP / "results"))
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--protocols",
        default="",
        help="comma list; default is every protocol for this family",
    )
    ap.add_argument("--tag-prefix", default="", help="prepended to output file tags")
    args = ap.parse_args()
    protocols = [p for p in args.protocols.split(",") if p] or FAMILY_PROTOCOLS[args.family]
    unknown = [p for p in protocols if p not in FAMILY_PROTOCOLS[args.family]]
    if unknown:
        raise SystemExit(f"protocols not valid for {args.family}: {unknown}")
    checkpoint = Path(args.checkpoint) if args.checkpoint else (
        STOCK_CKPT if args.family == "stock" else PORT_CKPT
    )
    if not checkpoint.is_file():
        raise SystemExit(f"missing checkpoint {checkpoint}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = list_items(Path(args.data_root), args.limit)
    n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    n_gpu = max(1, min(args.gpus, n_avail or 1, 2))
    total = sum(len(v) for _, v in items)
    print(
        f"START family={args.family} n={total} gpus={n_gpu} protocols={','.join(protocols)} "
        f"checkpoint={checkpoint}",
        flush=True,
    )
    args_dict = {
        "family": args.family,
        "protocols": protocols,
        "checkpoint": str(checkpoint),
        "config": str(Path(args.config).resolve()),
        "data_root": str(Path(args.data_root).resolve()),
    }
    part_dir = out_dir / f"_parts_{args.family}_{os.getpid()}"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_json = [str(part_dir / f"rank{r}.json") for r in range(n_gpu)]
    part_npz = [str(part_dir / f"rank{r}.npz") for r in range(n_gpu)]
    t0 = time.time()
    if n_gpu == 1:
        worker(0, items, args_dict, part_json[0], part_npz[0])
    else:
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        procs = []
        for r in range(n_gpu):
            chunk = [(s, imgs[r::n_gpu]) for s, imgs in items]
            p = ctx.Process(target=worker, args=(r, chunk, args_dict, part_json[r], part_npz[r]))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"worker exit code {p.exitcode}")
    wall = round(time.time() - t0, 1)
    merge_per_image(out_dir, args.family, protocols, part_npz, args.tag_prefix)
    write_protocol_outputs(
        out_dir, args.family, checkpoint, protocols, wall, n_gpu, args.tag_prefix
    )
    for p in part_json + part_npz:
        Path(p).unlink(missing_ok=True)
    part_dir.rmdir()
    print(f"FAMILY_DONE family={args.family} wall_s={wall}", flush=True)


if __name__ == "__main__":
    main()
