#!/usr/bin/env python3
"""Compare the paper-split SIR fine-tunes against the 20k baseline on Moon_3/5/7."""
from __future__ import annotations

import json
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
SCENES = ("Moon_3", "Moon_5", "Moon_7")
CLASSES = ("regolith", "rock", "crater", "mountain", "sky")
TAGS = ("sir01_s101", "sir01_s102", "sir02_s101", "sir02_s102")
PAPER_BASELINE = 89.96


def load(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def label_of(tag: str) -> str:
    sil = "0.1" if tag.startswith("sir01") else "0.2"
    seed = tag.split("_")[-1]
    return f"paper_ft_{tag} (SIL {sil}, seed {seed})"


def fmt(x, nd=4):
    return "—" if x is None else f"{float(x):.{nd}f}"


def main() -> int:
    base = load(PAPER / "results/paper_split_eval/summary.json")
    if base is None:
        raise SystemExit("missing results/paper_split_eval/summary.json")

    rows = [("baseline 20k", base, None)]
    for tag in TAGS:
        s = load(PAPER / f"results/paper_ft_{tag}_eval/summary.json")
        if s is not None:
            rows.append((label_of(tag), s, tag))

    base_mean = base["protocols"]["single_scale"]["paper_score_scene_mean_mIoU"]

    lines = [
        "# 论文划分 SIR 微调对比（Moon_3/5/7）",
        "",
        f"基线：`official_split_compare/results/paper_split_eval/paper_report.md`（20k，单尺度 **{base_mean*100:.2f}**）。",
        "微调：从该 20k 权重出发，SIR 2k iter × 4（SIL 0.1/0.2 × seeds 101/102），"
        "lr 3e-5、batch 32、warmup 100 + cosine、训练场景 1/2/4/6/8/9。",
        "",
        "## 主表（单尺度，论文口径）",
        "",
        "| 候选 | Moon_3 | Moon_5 | Moon_7 | 三场景平均 | 百分制 | Δ vs 基线 | vs 89.96 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s, _ in rows:
        p = s["protocols"]["single_scale"]
        m = {k: p["per_scene"][k]["mIoU"] for k in SCENES}
        lines.append(
            f"| {name} | {fmt(m['Moon_3'])} | {fmt(m['Moon_5'])} | {fmt(m['Moon_7'])} | "
            f"{fmt(p['paper_score_scene_mean_mIoU'])} | {p['paper_score_percent']:.2f} | "
            f"{100.0*(p['paper_score_scene_mean_mIoU']-base_mean):+.2f} pt | "
            f"{p['delta_vs_paper_baseline_pt']:+.2f} pt |"
        )

    lines += [
        "",
        "## 撞击坑 / 岩石 IoU（单尺度）",
        "",
        "| 候选 | 坑 M3 | 坑 M5 | 坑 M7 | 岩石 M3 | 岩石 M5 | 岩石 M7 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s, _ in rows:
        ps = s["protocols"]["single_scale"]["per_scene"]
        lines.append(
            f"| {name} | "
            + " | ".join(fmt(ps[k]["per_class_IoU"]["crater"]) for k in SCENES)
            + " | "
            + " | ".join(fmt(ps[k]["per_class_IoU"]["rock"]) for k in SCENES)
            + " |"
        )

    lines += [
        "",
        "## 次要协议（不用于选模）",
        "",
        "| 候选 | C0 平均 | I1a 平均 |",
        "|---|---:|---:|",
    ]
    for name, s, _ in rows:
        c0 = s["protocols"]["C0_equal_tta"]["paper_score_scene_mean_mIoU"]
        i1a = s["protocols"]["I1a_best_scale_per_class"]["paper_score_scene_mean_mIoU"]
        lines.append(f"| {name} | {fmt(c0)} | {fmt(i1a)} |")

    lines += ["", "## 逐场景逐类 IoU（单尺度）", ""]
    for name, s, _ in rows:
        lines += [f"### {name}", "", "| 场景 | 月壤 | 岩石 | 撞击坑 | 山体 | 天空 |", "|---|---:|---:|---:|---:|---:|"]
        for k in SCENES:
            pc = s["protocols"]["single_scale"]["per_scene"][k]["per_class_IoU"]
            lines.append(f"| {k} | " + " | ".join(fmt(pc[c]) for c in CLASSES) + " |")
        lines.append("")

    ranked = sorted(rows, key=lambda r: r[1]["protocols"]["single_scale"]["paper_score_scene_mean_mIoU"], reverse=True)
    best_name, best_s, _ = ranked[0]
    best_mean = best_s["protocols"]["single_scale"]["paper_score_scene_mean_mIoU"]
    lines += [
        "## 结论",
        "",
        f"- 单尺度最高：**{best_name}**，{best_mean*100:.2f}（基线 {base_mean*100:.2f}，"
        f"{100.0*(best_mean-base_mean):+.2f} pt）。",
        f"- 四个微调相对基线的变化："
        + "；".join(
            f"{n.split(' ')[0]} {100.0*(s['protocols']['single_scale']['paper_score_scene_mean_mIoU']-base_mean):+.2f} pt"
            for n, s, t in rows if t is not None
        )
        + "。",
        "- 单个种子只有一次训练，< 0.3 pt 的差异不应视为真实提升。",
        "",
        "## 注意",
        "",
        "- 上表是在论文测试集 Moon_3/5/7 上做的一次性对比；任何「最高」都只是测试集观测，"
        "不能反过来当作已验证的模型选择依据。",
        "- 本轮只用于论文线，**不影响比赛提交**（提交仍是 2026-11-18 的 I1a 版本）。",
        "- 测试标签只在评测脚本中读取，未参与训练。",
        "",
        "> AI生成",
    ]

    out = PAPER / "results/paper_sir_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(out), "candidates": [n for n, _, _ in rows],
                      "baseline": base_mean, "best": best_name, "best_mean": best_mean},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
