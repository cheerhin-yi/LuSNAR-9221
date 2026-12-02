#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate the official attribution ladder into the paper table.

Sources (all official split, Moon_3/5/7):
  stock    : stock_repro/results/stock_split_eval_*.json   (MMSeg reference)
  A0/B/C   : results/ladder/official_ladder_<ARM>_s<seed>_b<batch>_*.json
  E        : results/paper_split_eval/summary.json (first run)
             + results/ladder/official_ladder_M_ROW_BLV_*.json (if BLV kept)

Outputs mean/std per arm, per-class pooled IoU, and the attribution differences
(stock -> A0 -> B -> C -> E). Pure aggregation; no GPU.
"""
from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

SCRIPT = Path(__file__).resolve()
PAPER = SCRIPT.parents[1]
ROOT = PAPER.parent
TZ = ZoneInfo("Asia/Shanghai")
ARM_ORDER = ["stock", "A0", "B", "C", "E"]
ARM_MAP = {"A0": "A0", "V_B1C": "B", "M_ROW": "C", "M_ROW_BLV": "E", "M_BLV": "D"}
PAPER_BASELINE = 89.96


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def collect():
    rows = []
    for p in sorted(glob.glob(str(PAPER / "stock_repro" / "results" / "stock_split_eval_*.json"))):
        d = read(p)
        rows.append({"arm": "stock", "seed": None, "batch": None, "path": p,
                     "pooled": 100.0 * d["pooled_overall_mIoU"],
                     "scene_mean": d["paper_score_percent"],
                     "per_class": {k: (None if v is None else 100.0 * v)
                                   for k, v in d["pooled_per_class_IoU"].items()},
                     "checkpoint": d.get("checkpoint")})
    for p in sorted(glob.glob(str(PAPER / "results" / "ladder" / "official_ladder_*.json"))):
        name = Path(p).name
        try:
            body = name[len("official_ladder_"):-len(".json")]
            arm_raw, rest = body.split("_s", 1)
            seed, rest = rest.split("_b", 1)
            batch = rest.split("_", 1)[0]
        except ValueError:
            continue
        d = read(p)
        rows.append({"arm": ARM_MAP.get(arm_raw, arm_raw), "seed": int(seed), "batch": int(batch),
                     "path": p,
                     "pooled": 100.0 * d["pooled_overall_mIoU"],
                     "scene_mean": d["paper_score_percent"],
                     "per_class": {k: (None if v is None else 100.0 * v)
                                   for k, v in d["pooled_per_class_IoU"].items()},
                     "checkpoint": d.get("checkpoint")})
    first = PAPER / "results" / "paper_split_eval" / "summary.json"
    if first.exists():
        d = read(first)
        # first run = ROW+BLV, b48, seed 42
        if not any(r["arm"] == "E" and r["seed"] == 42 for r in rows):
            prot = d["protocols"]["single_scale"]
            rows.append({"arm": "E", "seed": 42, "batch": 48, "path": str(first),
                         "pooled": 100.0 * prot["pooled_overall_mIoU"],
                         "scene_mean": 100.0 * prot["paper_score_scene_mean_mIoU"],
                         "per_class": {k: (None if v is None else 100.0 * v)
                                       for k, v in prot["pooled_per_class_IoU"].items()},
                         "note": "first run (predates ablation)"})
    return rows


def stat(vals):
    a = np.asarray([v for v in vals if v is not None], float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if a.size > 1 else None,
            "values": [float(x) for x in a]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PAPER / "results" / "ladder_summary_2026-11-24"))
    args = ap.parse_args()
    rows = collect()
    table = {}
    for r in rows:
        table.setdefault(r["arm"], []).append(r)

    lines = [
        "# 官方划分归因阶梯汇总（自动生成）",
        "",
        f"- 生成时间：{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}",
        "- 协议：单尺度滑窗 crop512/stride256；主指标 pooled mIoU，次指标 scene-mean。",
        "- 规则：`results/preregistration_2026-11-24.md`（+ amendment1）。",
        f"- 文献 SegFormer 基线：{PAPER_BASELINE:.2f}（不同管线，仅量级对照）。",
        "",
        "| 配置 | n | pooled mean | pooled std | scene-mean | 种子 | 说明 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    stats = {}
    for arm in ARM_ORDER:
        if arm not in table:
            continue
        st = stat([r["pooled"] for r in table[arm]])
        sm = stat([r["scene_mean"] for r in table[arm]])
        stats[arm] = {"pooled": st, "scene_mean": sm,
                      "per_class": {k: stat([r["per_class"].get(k) for r in table[arm]])
                                    for k in ("regolith", "rock", "crater", "mountain", "sky")},
                      "runs": [{k: r[k] for k in ("seed", "batch", "path", "pooled")}
                               for r in table[arm]]}
        seeds = ",".join(str(r["seed"]) for r in table[arm] if r["seed"] is not None) or "—"
        note = "first run" if any(r.get("note") for r in table[arm]) else ""
        std_s = "—" if st["std"] is None else f"{st['std']:.2f}"
        lines.append(f"| {arm} | {st['n']} | {st['mean']:.2f} | {std_s} | "
                     f"{sm['mean']:.2f} | {seeds} | {note} |")

    # per-class table
    lines += ["", "## 逐类 pooled IoU（%）", "",
              "| 配置 | 月壤 | 岩石 | 撞击坑 | 山体 | 天空 |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm in ARM_ORDER:
        if arm not in stats:
            continue
        cells = []
        for k in ("regolith", "rock", "crater", "mountain", "sky"):
            v = stats[arm]["per_class"][k]
            cells.append("—" if not v else f"{v['mean']:.2f}")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")

    # attribution diffs
    def mean_of(a):
        return stats[a]["pooled"]["mean"] if a in stats and stats[a]["pooled"] else None

    diffs = [("stock", "A0", "管线差异（MMSeg→portable，无包装）"),
             ("A0", "B", "训练包装 V_B1C（RCS/mosaic/CC/ACW/坑加权）"),
             ("B", "C", "ROW"),
             ("C", "E", "BLV")]
    lines += ["", "## 归因差值（pooled，pt）", "",
              "| 对比 | Δ | 解释 |", "|---|---:|---|"]
    for a, b, why in diffs:
        x, y = mean_of(a), mean_of(b)
        d = None if x is None or y is None else y - x
        lines.append(f"| {a} → {b} | {'—' if d is None else f'{d:+.2f}'} | {why} |")
    lines += ["", "> n<3 的差值只作描述，不据此做方法声明。", "", "> AI生成", ""]

    out = Path(args.out)
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(
        {"rows": rows, "stats": stats,
         "deltas": {f"{a}->{b}": (None if mean_of(a) is None or mean_of(b) is None else mean_of(b) - mean_of(a))
                    for a, b, _ in diffs}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"runs": len(rows), "arms": list(stats),
                      "md": str(out.with_suffix('.md'))}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
