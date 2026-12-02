#!/usr/bin/env python3
"""Full official-train class frequency for the clean BLV arms.

Reads the same scene scan the trainer will rewrite into core_clean/lists.
Does not touch official_split_compare/lists or any smoke meta.
"""
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/mnt/data/LuSNAR_Seg")
sys.path.insert(0, str(ROOT / "tools" / "portable"))
from _lusnar_common import IGNORE, NUM_CLASSES, rgb_label_to_index, scan_scene_pairs  # noqa: E402

SCENES = (1, 2, 4, 6, 8, 9)
SCENE_ROOT = ROOT / "official_split_compare" / "data" / "train"
OUT = ROOT / "official_split_compare" / "core_clean" / "class_freq.json"


def one(path: str):
    lab = cv2.imread(path, cv2.IMREAD_COLOR)
    if lab is None:
        raise RuntimeError(path)
    idx = rgb_label_to_index(lab)
    counts = np.bincount(idx.ravel(), minlength=256).astype(np.int64)
    keep = counts[:NUM_CLASSES].copy()
    unmapped = int(counts[NUM_CLASSES:].sum() - counts[IGNORE]) if counts.size > IGNORE else int(counts[NUM_CLASSES:].sum())
    # bincount length 256 includes IGNORE at 255; unmapped is everything that is not 0..4
    unmapped = int(idx.size - keep.sum())
    return keep, unmapped


def main():
    pairs = []
    for sid in SCENES:
        pairs.extend(scan_scene_pairs(SCENE_ROOT, sid))
    labels = [b for _, b in pairs]
    blob = "\n".join(f"{a}\t{b}" for a, b in pairs).encode()
    print(f"pairs {len(pairs)}", flush=True)
    counts = np.zeros(NUM_CLASSES, np.int64)
    unmapped = 0
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, (keep, bad) in enumerate(pool.map(one, labels, chunksize=16), 1):
            counts += keep
            unmapped += bad
            if i % 500 == 0 or i == len(labels):
                print(f"counted {i}/{len(labels)}", flush=True)
    total = int(counts.sum())
    freq = (counts / max(total, 1)).tolist()
    payload = {
        "scenes": list(SCENES),
        "n_images": len(pairs),
        "class_counts": [int(x) for x in counts],
        "class_freq": freq,
        "labeled_pixels": total,
        "unmapped_pixels": int(unmapped),
        "pair_list_sha256": hashlib.sha256(blob).hexdigest(),
        "source": "scan_scene_pairs official_split_compare/data/train Moon_1/2/4/6/8/9",
        "note": "Used only by S_BLV and S_ROW_BLV. Not the 1600-image smoke meta.",
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "n": len(pairs), "freq": [round(x, 6) for x in freq], "unmapped": unmapped}))


if __name__ == "__main__":
    main()
