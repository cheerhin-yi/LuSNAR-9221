#!/usr/bin/env python3
"""Block bootstrap of pooled mIoU from per-image confusion matrices.

Frames are ordered by the timestamp in the filename. A gap larger than five
times the scene median starts a new segment. Blocks are 32 consecutive frames.
Resamples are stratified by scene. This describes dependence inside one scored
pass. It is not a seed-level test and it does not select a checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path("/mnt/data/LuSNAR_Seg/official_split_compare/gap_infer/results")
NAMES = ["regolith", "rock", "crater", "mountain", "sky"]
SCENES = (3, 5, 7)
BLOCK = 32
DRAWS = 2000
RNG = np.random.default_rng(0)


def miou(hist: np.ndarray) -> float:
    vals = []
    for c in range(5):
        tp = hist[c, c]
        denom = hist[c].sum() + hist[:, c].sum() - tp
        if denom > 0:
            vals.append(tp / denom)
    return float(np.mean(vals)) if vals else float("nan")


def blocks_for(path: Path):
    data = np.load(path, allow_pickle=False)
    scene = data["scene"].astype(np.int16)
    name = data["name"].astype(str)
    hist = data["hist"].astype(np.int64)
    by_scene = {}
    gap_notes = {}
    for s in SCENES:
        idx = np.flatnonzero(scene == s)
        order = idx[np.argsort(name[idx], kind="mergesort")]
        stamps = np.array([int(Path(name[i]).stem) for i in order], dtype=np.int64)
        gaps = np.diff(stamps) if len(stamps) > 1 else np.array([1])
        med = float(np.median(gaps)) if len(gaps) else 1.0
        if med <= 0:
            med = 1.0
        cut_after = np.flatnonzero(gaps > 5.0 * med)
        bounds = [0] + [int(i) + 1 for i in cut_after] + [len(order)]
        scene_blocks = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = order[a:b]
            for i in range(0, len(seg), BLOCK):
                sl = seg[i : i + BLOCK]
                scene_blocks.append(hist[sl].sum(axis=0))
        by_scene[s] = scene_blocks
        gap_notes[str(s)] = {
            "n_images": int(len(order)),
            "median_gap_ns": med,
            "n_segments": len(bounds) - 1,
            "n_blocks": len(scene_blocks),
        }
    point = np.zeros((5, 5), np.int64)
    for hs in by_scene.values():
        for h in hs:
            point += h
    return by_scene, gap_notes, point


def resample(by_scene, iid_images=None):
    total = np.zeros((5, 5), np.int64)
    for s, hs in by_scene.items():
        if not hs:
            continue
        draw = RNG.integers(0, len(hs), size=len(hs))
        for j in draw:
            total += hs[j]
    return miou(total)


def percentile_band(samples):
    lo, mid, hi = np.percentile(samples, [2.5, 50, 97.5])
    return {"p2.5": float(lo), "p50": float(mid), "p97.5": float(hi)}


def crater_frame_stats(path: Path):
    data = np.load(path, allow_pickle=False)
    hist = data["hist"].astype(np.int64)
    crater_gt = hist[:, 2, :].sum(axis=1)
    rock_gt = hist[:, 1, :].sum(axis=1)
    return {
        "n_images": int(len(crater_gt)),
        "frames_with_crater_gt": int((crater_gt > 0).sum()),
        "frames_with_rock_gt": int((rock_gt > 0).sum()),
        "crater_gt_pixels": int(crater_gt.sum()),
        "rock_gt_pixels": int(rock_gt.sum()),
        "note": (
            "A frame count is not a count of physical craters. The same crater "
            "is photographed across many consecutive frames."
        ),
    }


def main():
    files = sorted(OUT.glob("*_per_image.npz"))
    files = [p for p in files if "smoke_" not in str(p) and "/smoke" not in str(p)]
    if not files:
        raise SystemExit(f"no per-image npz in {OUT}")
    report = {"block": BLOCK, "draws": DRAWS, "seed": 0, "items": {}}
    frame_stats_done = False
    for path in files:
        by_scene, notes, point = blocks_for(path)
        samples = np.array([resample(by_scene) for _ in range(DRAWS)])
        item = {
            "point_pooled_mIoU": miou(point),
            "block_bootstrap_95": percentile_band(samples),
            "segments": notes,
        }
        if not frame_stats_done:
            item["class_presence"] = crater_frame_stats(path)
            frame_stats_done = True
        report["items"][path.name] = item
        band = item["block_bootstrap_95"]
        print(
            f"BOOT {path.name} point={item['point_pooled_mIoU']:.6f} "
            f"ci=[{band['p2.5']:.6f},{band['p97.5']:.6f}]",
            flush=True,
        )
    dest = OUT / "block_bootstrap.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {dest}", flush=True)


if __name__ == "__main__":
    main()
