#!/usr/bin/env python3
"""Error tables and loss diagnosis from files that already exist.

Does not rescore images and does not treat n=3 Welch tests as a decision.
"""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/data/LuSNAR_Seg")
OUT = ROOT / "official_split_compare" / "gap_infer" / "results"
NAMES = ["regolith", "rock", "crater", "mountain", "sky"]
LOG_DIR = ROOT / "official_split_compare" / "core_clean" / "logs"
HIST_DIRS = [
    ROOT / "official_split_compare" / "core_clean" / "results",
    ROOT / "official_split_compare" / "strong_b5" / "results",
]


def iou_from_hist(hist: np.ndarray):
    ious = []
    for c in range(5):
        tp = hist[c, c]
        denom = hist[c].sum() + hist[:, c].sum() - tp
        ious.append(float(tp / denom) if denom else float("nan"))
    present = [x for x in ious if x == x]
    return ious, float(np.mean(present))


def row_rates(hist: np.ndarray):
    """P(pred=j | gt=i). hist rows are GT."""
    rates = np.full((5, 5), np.nan)
    for i in range(5):
        s = hist[i].sum()
        if s:
            rates[i] = hist[i] / s
    return rates


def load_hists():
    rows = []
    for folder in HIST_DIRS:
        for path in sorted(folder.glob("*_hist.npz")):
            data = np.load(path)
            hist = np.asarray(data["pooled"], dtype=np.int64)
            ious, miou = iou_from_hist(hist)
            m = re.search(r"official_(.+)_s(\d+)_", path.name)
            rows.append(
                {
                    "file": path.name,
                    "arm": m.group(1) if m else path.name,
                    "seed": int(m.group(2)) if m else None,
                    "pooled_mIoU_from_hist": miou,
                    "per_class_IoU": {NAMES[i]: ious[i] for i in range(5)},
                    "gt_pixels": {NAMES[i]: int(hist[i].sum()) for i in range(5)},
                    "pred_given_gt": {
                        NAMES[i]: {NAMES[j]: (None if math.isnan(row_rates(hist)[i, j]) else float(row_rates(hist)[i, j]))
                                   for j in range(5)}
                        for i in range(5)
                    },
                    "hist": hist.tolist(),
                }
            )
    return rows


def parse_losses():
    out = {}
    for path in sorted(LOG_DIR.glob("train_S_*_b24.log")):
        m = re.search(r"train_(S_[A-Za-z0-9]+)_20k_core_s(\d+)_b24", path.name)
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        points = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("{'iter':"):
                continue
            try:
                rec = ast.literal_eval(line)
            except Exception:
                continue
            if "loss" in rec and "checkpoint" not in rec:
                points.append((int(rec["iter"]), float(rec["loss"])))
        picked = {}
        for want in (50, 2000, 8000, 14000, 20000):
            near = min(points, key=lambda t: abs(t[0] - want)) if points else None
            if near and abs(near[0] - want) <= 25:
                picked[str(want)] = {"iter": near[0], "loss": near[1]}
        losses = [y for _, y in points]
        out.setdefault(arm, {})[str(seed)] = {
            "n_logged": len(points),
            "loss_at": picked,
            "loss_min": min(losses) if losses else None,
            "loss_max_after_1000": max((y for i, y in points if i >= 1000), default=None),
            "final_loss": points[-1][1] if points else None,
        }
    return out


def welch(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = float(a.mean() - b.mean())
    se = math.sqrt(va / na + vb / nb)
    t = diff / se if se else float("inf")
    # Welch–Satterthwaite df, then a two-sided t survival via a regularized
    # beta is more code than this advisory table needs. Report t and df only.
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return {"diff": diff, "t": t, "df": df, "n": [na, nb]}


def main():
    hists = load_hists()
    by_arm = {}
    for row in hists:
        if row["arm"].startswith("B5"):
            continue
        by_arm.setdefault(row["arm"], []).append(row["pooled_mIoU_from_hist"])
    base = by_arm.get("S_BASE", [])
    tests = {
        arm: welch(vals, base)
        for arm, vals in by_arm.items()
        if arm != "S_BASE" and len(vals) == 3 and len(base) == 3
    }
    # Mean conditional rates for the four clean arms.
    mean_rates = {}
    for arm in ("S_BASE", "S_ROW", "S_BLV", "S_ROW_BLV"):
        mats = []
        for row in hists:
            if row["arm"] == arm:
                mats.append(np.asarray(row["hist"], dtype=np.float64))
        if not mats:
            continue
        # Average the normalized rows, not the raw counts, so a seed is one vote.
        rates = np.stack([row_rates(m) for m in mats])
        mean_rates[arm] = {
            "n_seeds": len(mats),
            "mean_P_pred_given_gt": {
                NAMES[i]: {NAMES[j]: float(rates[:, i, j].mean()) for j in range(5)}
                for i in range(5)
            },
            "mean_per_class_IoU": {
                NAMES[i]: float(np.mean([iou_from_hist(m)[0][i] for m in mats]))
                for i in range(5)
            },
        }
    payload = {
        "role": "description of existing confusion matrices and training logs",
        "hist_definition": "pooled hist[gt, pred] from the finished eval npz",
        "n3_welch_advisory_only": {
            "note": "n=3. t and df are reported. This is not a license to write that ROW is harmful.",
            "versus_S_BASE": tests,
            "means": {arm: float(np.mean(v)) for arm, v in by_arm.items()},
        },
        "conditional_confusion": mean_rates,
        "loss_curves": parse_losses(),
        "arms": [
            {k: v for k, v in row.items() if k != "hist"}
            for row in hists
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "existing_error_and_loss.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {dest}")
    for arm, info in payload["loss_curves"].items():
        for seed, rec in info.items():
            at = rec["loss_at"]
            brief = " ".join(f"{k}:{at[k]['loss']:.5f}" for k in ("2000", "8000", "14000", "20000") if k in at)
            print(f"LOSS {arm} s{seed} n={rec['n_logged']} {brief}")


if __name__ == "__main__":
    main()
