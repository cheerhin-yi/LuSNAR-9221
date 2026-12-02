#!/usr/bin/env python3
"""Save a few low-IoU frames for the portable S_BASE seed-42 slide.

Illustrates where rock and crater pixels go. Does not choose a checkpoint.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parent))
import cross_eval as ce  # noqa: E402

OUT = ce.GAP / "results"
DEST = OUT / "failures"
NAMES = {1: "rock", 2: "crater"}


def colorize(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    for color, cid in ce.COLOR_TO_ID.items():
        rgb[mask == cid] = color
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def candidates(hist, class_id, min_gt):
    gt = hist[:, class_id, :].sum(axis=1)
    tp = hist[:, class_id, class_id]
    fp = hist[:, :, class_id].sum(axis=1) - tp
    denom = gt + fp
    iou = np.full(len(hist), np.nan)
    ok = denom > 0
    iou[ok] = tp[ok] / denom[ok]
    keep = gt >= min_gt
    return gt, iou, keep


def main():
    path = OUT / "portable_weights__portable_slide_bf16_per_image.npz"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    data = np.load(path, allow_pickle=False)
    scene = data["scene"].astype(int)
    name = data["name"].astype(str)
    hist = data["hist"].astype(np.int64)
    chosen = []
    for class_id, label in NAMES.items():
        gt, iou, keep = candidates(hist, class_id, min_gt=400)
        order = np.argsort(np.where(keep, iou, 2.0))
        picked = 0
        for i in order:
            if not keep[i]:
                continue
            key = (int(scene[i]), name[i])
            if any(c["scene"] == key[0] and c["name"] == key[1] for c in chosen):
                continue
            chosen.append(
                {
                    "reason": f"low_{label}_iou",
                    "scene": int(scene[i]),
                    "name": name[i],
                    "iou": float(iou[i]),
                    "gt_pixels": int(gt[i]),
                }
            )
            picked += 1
            if picked == 4:
                break
    if not chosen:
        raise SystemExit("no frames passed the pixel floor")
    device = torch.device("cuda:0")
    model = ce.load_portable(device, ce.PORT_CKPT)
    DEST.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in chosen:
        ip = ce.PAPER / "data" / "test" / f"Moon_{item['scene']}" / "color" / item["name"]
        gp = ce.PAPER / "data" / "test" / f"Moon_{item['scene']}" / "label" / item["name"]
        img = ce.read_bgr(ip)
        gt = ce.load_gt(gp)
        pred = ce.portable_slide_native(model, img, device)
        panel = np.concatenate([img, colorize(gt), colorize(pred)], axis=1)
        stem = f"{item['reason']}_Moon{item['scene']}_{Path(item['name']).stem}"
        cv2.imwrite(str(DEST / f"{stem}.png"), panel)
        item["file"] = f"{stem}.png"
        item["panel"] = "BGR image | GT color | portable S_BASE seed 42 slide prediction"
        manifest.append(item)
        print(f"SAVED {stem} iou={item['iou']:.4f} gt={item['gt_pixels']}", flush=True)
    (DEST / "manifest.json").write_text(
        json.dumps(
            {
                "role": "qualitative errors, not a checkpoint selection",
                "checkpoint": str(ce.PORT_CKPT),
                "frames": manifest,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"WROTE {DEST / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
