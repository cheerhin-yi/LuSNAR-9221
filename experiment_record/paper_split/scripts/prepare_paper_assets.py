#!/usr/bin/env python3
"""Prepare paper-split smoke assets (rarity weights + CC paste bank).

Paper split: train Moon_1/2/4/6/8/9, test Moon_3/5/7 (LuSNAR paper).
Only the six training scenes are scanned here; Moon_3/5/7 labels are never read
by this script or by training.

Outputs (isolated): official_split_compare/data/smoke/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / "tools" / "portable"))

from lusnar_smoke_compare import prepare_smoke_assets  # noqa: E402

TRAIN_SCENES = (1, 2, 4, 6, 8, 9)
FORBIDDEN = ("Moon_3", "Moon_5", "Moon_7")


def main() -> int:
    scene_root = PAPER / "data" / "train"
    smoke_dir = PAPER / "data" / "smoke"
    prepare_smoke_assets(
        scene_root,
        smoke_dir,
        force=False,
        train_scenes=TRAIN_SCENES,
        val_scene=None,
        note="paper split train Moon_1/2/4/6/8/9; no val; Moon_3/5/7 never read",
    )

    meta = json.loads((smoke_dir / "meta.json").read_text(encoding="utf-8"))
    train_sub = (smoke_dir / "train_sub.txt").read_text(encoding="utf-8")
    val_sub_path = smoke_dir / "val_sub.txt"
    val_sub = val_sub_path.read_text(encoding="utf-8") if val_sub_path.exists() else ""

    leaked = [p for p in FORBIDDEN if p in train_sub or p in val_sub]
    if leaked:
        raise SystemExit(f"REFUSE: paper test scene leaked into smoke assets: {leaked}")
    if val_sub.strip():
        raise SystemExit("REFUSE: paper smoke assets must not contain validation pairs")

    print(
        json.dumps(
            {
                "smoke_dir": str(smoke_dir),
                "train_scenes": list(TRAIN_SCENES),
                "train_sub": int(meta["train_n"]),
                "val_sub": int(meta["val_n"]),
                "bank_counts": meta["bank_counts"],
                "class_freq": [round(float(x), 4) for x in meta["class_freq"]],
                "leak_check": "ok (no Moon_3/5/7 paths)",
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
