#!/usr/bin/env python3
"""Block length 100, same segment rule as the block-32 bootstrap. New output file."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

SRC_SCRIPT = Path(
    "/mnt/data/LuSNAR_Seg/official_split_compare/gap_infer/scripts/block_bootstrap.py"
)
OUT = Path(
    "/mnt/data/LuSNAR_Seg/official_split_compare/protocol_study/results/block_bootstrap_b100.json"
)
FILES = [
    "portable_weights__portable_slide_bf16_per_image.npz",
    "s43__portable_weights__portable_slide_bf16_per_image.npz",
    "s44__portable_weights__portable_slide_bf16_per_image.npz",
    "stock_weights__stock_slide_fp32_per_image.npz",
]


def load_mod():
    spec = importlib.util.spec_from_file_location("bb32", SRC_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.BLOCK = 100
    mod.RNG = np.random.default_rng(0)
    return mod


def main():
    mod = load_mod()
    report = {"block": 100, "draws": mod.DRAWS, "seed": 0, "items": {}}
    src = Path("/mnt/data/LuSNAR_Seg/official_split_compare/gap_infer/results")
    for name in FILES:
        path = src / name
        by_scene, notes, point = mod.blocks_for(path)
        samples = np.array([mod.resample(by_scene) for _ in range(mod.DRAWS)])
        lo, mid, hi = np.percentile(samples, [2.5, 50, 97.5])
        report["items"][name] = {
            "point_pooled_mIoU": mod.miou(point),
            "p2.5": float(lo),
            "p50": float(mid),
            "p97.5": float(hi),
            "segments": notes,
        }
        print(
            f"BOOT {name} {mod.miou(point):.6f} [{lo:.6f}, {hi:.6f}]",
            flush=True,
        )
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {OUT}", flush=True)


if __name__ == "__main__":
    main()
