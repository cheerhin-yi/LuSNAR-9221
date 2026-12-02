#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate dev-holdout seed runs and apply the pre-registered decision rules.

Reads `dev_holdout/results/{moon6,moon8}_eval_<ARM>_s<seed>_b<batch>.json` and writes
a markdown + JSON summary. Pure aggregation: no model, no GPU.

Pre-registration: official_split_compare/results/preregistration_2026-11-24.md
  ROW enters the method iff  mean(C-B) >= +0.5 pt on BOTH folds
                            and crater gain >= +1.5 pt on BOTH folds
                            and mean(paired diff) > std(paired diff).
  BLV is kept iff mean(E-C) > 0 and mean(E-C) > std(E-C) (fold 1 primary).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

SCRIPT = Path(__file__).resolve()
DEV = SCRIPT.parents[1]
RESULTS = DEV / "results"
ARMS = {"V_B1C": "B", "M_ROW": "C", "M_BLV": "D", "M_ROW_BLV": "E"}
FOLDS = {"moon6": "Moon_6", "moon8": "Moon_8"}
TZ = ZoneInfo("Asia/Shanghai")


def load_runs():
    runs = {}
    for p in sorted(RESULTS.glob("moon*_eval_*_s*_b*.json")):
        if p.name.endswith("_hist.npy"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        label = d.get("label") or p.stem
        # label pattern ARM_s<seed>_b<batch>; also skip the 2k smoke runs
        parts = label.split("_s")
        if len(parts) != 2 or "_b" not in parts[1]:
            continue
        arm, rest = parts
        seed, batch = rest.split("_b")
        if arm not in ARMS or not seed.isdigit():
            continue
        if d.get("ckpt_iter") not in (20000, None):
            continue
        prefix = p.name.split("_eval_")[0]
        if prefix not in FOLDS:
            continue
        key = (FOLDS[prefix], ARMS[arm], int(seed))
        runs[key] = {
            "path": str(p),
            "mIoU": float(d["pooled_mIoU"]) * 100.0,
            "crater": d.get("pooled_per_class_IoU", {}).get("crater"),
            "ckpt_iter": d.get("ckpt_iter"),
            "n_images": d.get("n_images"),
        }
    return runs


def stats(vals):
    a = np.asarray([v for v in vals if v is not None], float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if a.size > 1 else None,
            "values": [float(x) for x in a]}


def paired(runs, fold, arm_a, arm_b, field):
    out = []
    for (f, a, s), va in runs.items():
        if f != fold or a != arm_a:
            continue
        vb = runs.get((fold, arm_b, s))
        if not vb:
            continue
        x, y = va.get(field), vb.get(field)
        if x is None or y is None:
            continue
        out.append((s, float(x) - float(y)))
    return out


def summarize(runs):
    folds = sorted({k[0] for k in runs})
    arms = [a for a in ARMS.values() if any(k[1] == a for k in runs)]
    table = {}
    for f in folds:
        table[f] = {}
        for a in arms:
            vals = [r["mIoU"] for (ff, aa, s), r in runs.items() if ff == f and aa == a]
            table[f][a] = stats(vals)

    decisions = {}
    cb = {}
    for f in folds:
        d = paired(runs, f, "C", "B", "mIoU")
        c = paired(runs, f, "C", "B", "crater")
        cb[f] = {
            "mIoU_diff": stats([v for _, v in d]),
            # crater values are fractions in the JSON -> convert to points
            "crater_diff_pt": stats([100.0 * v for _, v in c]),
            "seeds": [s for s, _ in d],
        }

    combined = [v for f in folds for _, v in paired(runs, f, "C", "B", "mIoU")]
    combined_stats = stats(combined)
    ok = bool(
        folds and all(cb[f]["mIoU_diff"] and cb[f]["mIoU_diff"]["mean"] >= 0.5 for f in folds)
        and all(cb[f]["crater_diff_pt"] and cb[f]["crater_diff_pt"]["mean"] >= 1.5 for f in folds)
        and combined_stats and combined_stats["std"] is not None
        and combined_stats["mean"] > combined_stats["std"]
    )
    decisions["ROW_enters_method"] = ok
    decisions["C_minus_B"] = cb
    decisions["C_minus_B_combined"] = combined_stats

    ec = {}
    for f in folds:
        d = paired(runs, f, "E", "C", "mIoU")
        ec[f] = {
            "mIoU_diff": stats([v for _, v in d]),
            "seeds": [s for s, _ in d],
        }
    blv_ok = False
    if "Moon_6" in ec and ec["Moon_6"]["mIoU_diff"]:
        st = ec["Moon_6"]["mIoU_diff"]
        blv_ok = st["n"] >= 2 and st["mean"] > st["std"]
    decisions["BLV_kept"] = bool(blv_ok)
    decisions["E_minus_C"] = ec
    return table, decisions


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def write_md(path, runs, table, decisions):
    lines = [
        "# Dev-holdout 多种子汇总（自动生成）",
        "",
        f"- 生成时间（Asia/Shanghai）：{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}",
        "- 规则来源：`official_split_compare/results/preregistration_2026-11-24.md`",
        f"- 读取 run 数：{len(runs)}",
        "",
        "## 1. 各 fold / 臂 pooled mIoU（%）",
        "",
        "| fold | 臂 | n | mean | std | 个体 |",
        "|---|---|---:|---:|---:|---|",
    ]
    order = {"B": 0, "C": 1, "D": 2, "E": 3}
    for f in sorted(table):
        for a in sorted(table[f], key=lambda x: order.get(x, 9)):
            st = table[f][a]
            if not st:
                continue
            vals = ", ".join(f"{v:.2f}" for v in st["values"])
            lines.append(f"| {f} | {a} | {st['n']} | {fmt(st['mean'])} | {fmt(st['std'])} | {vals} |")
    lines += ["", "## 2. ROW：C − B", ""]
    for f, d in decisions["C_minus_B"].items():
        st = d["mIoU_diff"]
        cr = d["crater_diff_pt"]
        lines.append(f"- **{f}**：mIoU 差 mean={fmt(st['mean'] if st else None)} "
                     f"std={fmt(st['std'] if st else None)}（seeds {d['seeds']}）；"
                     f"撞击坑差 mean={fmt(cr['mean'] if cr else None)} pt")
    comb = decisions["C_minus_B_combined"]
    lines += [
        f"- 合并（fold×seed）：mean={fmt(comb['mean'] if comb else None)}，"
        f"std={fmt(comb['std'] if comb else None)}，n={comb['n'] if comb else 0}",
        "",
        f"**判定：ROW 进入方法 = {'是' if decisions['ROW_enters_method'] else '否'}**"
        "（要求两 fold mIoU 差 ≥ +0.50、坑差 ≥ +1.5、且 mean > std）",
        "",
        "## 3. BLV：E − C（fold 1 为主）",
        "",
    ]
    for f, d in decisions["E_minus_C"].items():
        st = d["mIoU_diff"]
        lines.append(f"- **{f}**：mIoU 差 mean={fmt(st['mean'] if st else None)} "
                     f"std={fmt(st['std'] if st else None)}（seeds {d['seeds']}）")
    lines += [
        "",
        f"**判定：BLV 保留 = {'是' if decisions['BLV_kept'] else '否'}**"
        "（要求 mean > 0 且 mean > std）",
        "",
        "> 注意：D/E 的差异在既定口径（≤0.5 pt 噪声边缘）下通常不显著；"
        "所有结论必须与第一行 seed 42 的首次结果一起披露。",
        "",
        "> AI生成",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "seed_summary_2026-11-24"))
    args = ap.parse_args()
    runs = load_runs()
    table, decisions = summarize(runs)
    out = Path(args.out)
    out.with_suffix(".json").write_text(
        json.dumps({"runs": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in runs.items()},
                    "table": table, "decisions": decisions}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    write_md(out.with_suffix(".md"), runs, table, decisions)
    print(json.dumps({"runs": len(runs), "json": str(out.with_suffix('.json')),
                      "md": str(out.with_suffix('.md')),
                      "ROW_enters_method": decisions["ROW_enters_method"],
                      "BLV_kept": decisions["BLV_kept"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
