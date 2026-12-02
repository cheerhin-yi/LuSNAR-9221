#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare ROW mechanism outputs for B (V_B1C) vs C (M_ROW).

Reads `dev_holdout/results/mechanism/mechanism_<scene>_<ARM>_s<seed>_b<batch>_*.json`
and reports, per fold:
  - per-row-band crater IoU / recall and the C-B delta (does the gain sit in the far bands?)
  - per-crater-instance IoU distribution (mean/median/fraction>=0.5) and delta
  - vertical-shift stress test: pooled mIoU / crater IoU vs dy, and the degradation
Pure aggregation; no GPU.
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
DEV = SCRIPT.parents[1]
TZ = ZoneInfo("Asia/Shanghai")


def load(dirp, scene, arm, seed="42"):
    pat = str(Path(dirp) / f"mechanism_{scene.lower()}_{arm}_s{seed}_b*_*.json")
    files = sorted(glob.glob(pat))
    if not files:
        return None
    return json.loads(Path(files[-1]).read_text(encoding="utf-8")), files[-1]


def delta(a, b):
    if a is None or b is None:
        return None
    return 100.0 * (b - a)


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEV / "results" / "mechanism"))
    ap.add_argument("--out", default=str(DEV / "results" / "mechanism_summary_2026-11-24"))
    args = ap.parse_args()

    folds = [("Moon_6", "moon6"), ("Moon_8", "moon8")]
    data = {}
    lines = [
        "# ROW 机制分析汇总（B vs C）",
        "",
        f"- 生成时间：{datetime.now(TZ).strftime('%Y-%m-%d %H:%M:%S')}",
        "- 用途：解释既有结果，不参与任何模型/配置选择。",
        "- 注意：帧不是独立样本；逐坑/逐带数字只条件于本 fold 的物理坑。",
        "",
    ]
    summary = {}
    for scene, key in folds:
        b = load(args.dir, scene, "V_B1C")
        c = load(args.dir, scene, "M_ROW")
        if not b or not c:
            lines += [f"## {scene}", "", "缺失 B 或 C 的机制结果，跳过。", ""]
            continue
        bd, bp = b
        cd, cp = c
        entry = {"B": bp, "C": cp}

        lines += [f"## {scene}", "", "### 行带（撞击坑 IoU / 召回）", "",
                  "| band | B IoU | C IoU | Δ IoU | B rec | C rec | Δ rec |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        band_rows = []
        for rb, rc in zip(bd.get("bands", []), cd.get("bands", [])):
            bi = rb["per_class_IoU"].get("crater")
            ci = rc["per_class_IoU"].get("crater")
            br, cr = rb.get("crater_recall"), rc.get("crater_recall")
            band_rows.append({"band": rb["band"], "B": bi, "C": ci, "d": delta(bi, ci),
                              "B_rec": br, "C_rec": cr, "d_rec": None if br is None or cr is None else cr - br})
            lines.append(f"| {rb['band']} | {fmt(bi)} | {fmt(ci)} | "
                         f"{'—' if bi is None or ci is None else f'{100*(ci-bi):+.2f}'} | "
                         f"{fmt(br)} | {fmt(cr)} | "
                         f"{'—' if br is None or cr is None else f'{100*(cr-br):+.2f}'} |")
        entry["bands"] = band_rows
        top = [r for r in band_rows if r["d"] is not None]
        upper = [r for r in top if r["band"] >= 4]
        entry["band_delta_overall"] = float(np.mean([r["d"] for r in top])) if top else None
        entry["band_delta_upper"] = float(np.mean([r["d"] for r in upper])) if upper else None
        lines += ["",
                  f"- 全带平均 Δ：{fmt(entry['band_delta_overall'])} pt；"
                  f"上半（band≥4）平均 Δ：{fmt(entry['band_delta_upper'])} pt",
                  ""]

        lines += ["### 逐坑实例（GT 连通域，面积≥阈值）", "",
                  "| 指标 | B | C | Δ |", "|---|---:|---:|---:|"]
        bs, cs = bd.get("instances_summary", {}), cd.get("instances_summary", {})
        inst = {}
        for k, label in (("n_instances", "实例数"), ("mean_iou", "mean IoU"),
                         ("median_iou", "median IoU"),
                         ("frac_iou_ge_0.5", "IoU≥0.5 比例"),
                         ("frac_any_overlap", "有重叠比例")):
            x, y = bs.get(k), cs.get(k)
            inst[k] = {"B": x, "C": y, "d": delta(x, y)}
            lines.append(f"| {label} | {fmt(x)} | {fmt(y)} | {fmt(delta(x, y))} |")
        entry["instances"] = inst
        lines += ["", "### 竖直平移压力测试（pooled mIoU / 撞击坑 IoU）", "",
                  "| dy | B mIoU | C mIoU | Δ mIoU | B crater | C crater | Δ crater |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        sh = {}
        for dy in bd.get("shift", {}):
            bsh = bd["shift"].get(dy, {})
            csh = cd["shift"].get(dy, {})
            bm, cm = bsh.get("pooled_mIoU"), csh.get("pooled_mIoU")
            bc = (bsh.get("per_class_IoU") or {}).get("crater")
            cc = (csh.get("per_class_IoU") or {}).get("crater")
            sh[dy] = {"B_mIoU": bm, "C_mIoU": cm, "B_crater": bc, "C_crater": cc}
            lines.append(f"| {dy} | {fmt(bm)} | {fmt(cm)} | "
                         f"{'—' if bm is None or cm is None else f'{100*(cm-bm):+.2f}'} | "
                         f"{fmt(bc)} | {fmt(cc)} | "
                         f"{'—' if bc is None or cc is None else f'{100*(cc-bc):+.2f}'} |")
        # degradation relative to dy=0
        deg = {}
        for arm, m in (("B", 0), ("C", 1)):
            base = sh.get("0", {}).get(f"{arm}_mIoU")
            if base is None:
                continue
            deg[arm] = {dy: (None if v[f"{arm}_mIoU"] is None else v[f"{arm}_mIoU"] - base)
                        for dy, v in sh.items()}
        entry["shift"] = sh
        entry["shift_degradation"] = deg
        if deg.get("B") and deg.get("C"):
            bmax = max(abs(v) for v in deg["B"].values() if v is not None)
            cmax = max(abs(v) for v in deg["C"].values() if v is not None)
            entry["robustness"] = {"B_max_abs_drop": float(bmax), "C_max_abs_drop": float(cmax)}
            lines += ["",
                      f"- 相对 dy=0 的最大跌幅：B {100*bmax:.2f} pt，C {100*cmax:.2f} pt。"
                      "若 C 明显大于 B，说明 ROW 依赖绝对行坐标（可作为局限性/改进动机）。", ""]
        summary[scene] = entry

    out = Path(args.out)
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(json.dumps({"scenes": list(summary), "md": str(out.with_suffix('.md'))},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
