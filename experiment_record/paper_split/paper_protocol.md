# 论文口径（LuSNAR 官方划分）实验协议 · 预注册

记录时间：2026-11-19 11:20（Asia/Shanghai），**任何测试集结果产出之前**。
目录：`official_split_compare/`（与比赛交付线完全隔离）。

## 1. 划分

| 用途 | 场景 | 有效 (color,label) 对 |
|---|---|---:|
| 训练 | Moon_1 / 2 / 4 / 6 / 8 / 9 | 1094 + 1597 + 1320 + 1102 + 1351 + 2087 = **8551** |
| 测试 | Moon_3 / 5 / 7 | 1231 + 1600 + 1627 = **4458** |

- 训练场景 2/4/9 使用 `data/Moon_{2,4,9}/image0/{color,label}`（官方训练集自带标签）。
- 测试场景 3/5/7 使用 `data/train/Moon_{3,5,7}/{color,label}`，标签为官方 RGB 调色板。
- 测试标签不参与训练、不参与选模、不参与超参调整；只在最后一次性评分时读取。

## 2. 训练配方（与比赛交付权重一致，不额外调参）

| 项 | 值 |
|---|---|
| 模型 | SegFormer-B2 + V_B1C + ROW + BLV（`M_ROW_BLV`） |
| crop / batch | 512 / 48 每卡，2×RTX 4090 DDP |
| 迭代 / lr / 精度 | 20000 / 6e-5 / bf16 |
| 种子 | 42 |
| 验证集 | 无（`--no-val`），保存 `last.pth` |
| 采样 | 全训练集 crater 加权采样 + ACW + CC paste + mosaic |
| 预训练 | `pretrained/mit_b2_20220624-66e8bf70.pth` |

Smoke 资产（rarity 权重、CC bank）只从 6 个训练场景抽取 1600 张构建；
`scripts/prepare_paper_assets.py` 会断言 Moon_3/5/7 未出现在资产列表中。

## 3. 评测协议（先冻结）

- 推理：滑窗 crop 512、stride 256；图像按原尺寸 1024×1024 推理。
- **主指标**：单尺度（scale 1.0）mIoU。
  - 每个场景只对「该场景 GT 中确实有像素」的类别求 IoU 平均；
  - 三场景 mIoU 再取平均，作为论文口径分数，与论文 SegFormer 基线 **89.96** 比较。
- 次要指标（只报告，不用于选模）：
  - C0：0.75/1.0/1.25 等权 logits 平均；
  - I1a：逐类尺度权重，冻结自比赛 Scene5 阶段。由于 Moon_5 在本划分中是测试场景，
    I1a 的权重来源与测试集有间接关系，因此不作为论文主结果。

## 4. 输出

- 权重：`official_split_compare/work_dirs/train_ROW_BLV_20k_paper_split/last.pth`
- 评测：`official_split_compare/results/paper_split_eval/{summary.json,paper_report.md}`
- 汇总副本：`official_split_compare/results/paper_report.md`
- 日志：`official_split_compare/logs/`

说明：正式训练开始后、本文件定稿前，评测脚本曾用**比赛权重**在 Moon_3/5/7 各取 1 张
做过程序连通性自检（仅验证脚本能跑通、报告能生成），输出已删除；该自检不涉及本论文
权重，也没有用于任何选模或调参。论文权重的测试集结果只会在训练结束后一次性产出。

## 5. 隔离声明

- 本轮结果不用于比赛提交，比赛提交保持 `results/submit_20261118_i1a_best/` 不变。
- 所有文件只写入 `official_split_compare/`；共享训练代码只做了向后兼容的可选参数扩展
  （`prepare_smoke_assets(..., train_scenes=None, val_scene=VAL_SCENE)`），默认行为不变。

> AI生成
